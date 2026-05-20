"""
environment_formation_v2.py — Multi-AUV Formation Gymnasium Environment (V2)
=============================================================================
Core learning task:
  Follower detects Leader via SONAR scan + acoustic modem → maintains formation.

Leader uses a 7-waypoint state machine (6 segments of 5m each).
Bidirectional acoustic modems: leader→follower and follower→leader.
Sonar-based leader detection combined with dead-reckoning gives rich obs.

Observation: Box(40,) float32, clipped [-1, 1]
Action:      Box(3,)  float32, [-1, 1]
  [0] surge × 0.4  → cmd_vel.linear.x  (thruster node inverts via surge_sign=-1)
  [1] yaw   × 0.4  → cmd_vel.angular.z
  [2] heave × 0.15 → cmd_vel.linear.z

Observation layout (40 dims):
  [0-4]   Own state: x/100, y/100, z/100, sin(yaw), cos(yaw)
  [5-7]   Goal:      (gx-fx)/100, (gy-fy)/100, dist_to_goal/100
  [8-15]  Leader acoustic: lx/100, ly/100, lz/100, sin(lyaw), cos(lyaw),
                           data_age/10, leader_surge/0.5, bearing_to_leader/pi
  [16-19] Formation error: ex/10, ey/10, ez/10, 3d_dist/10
  [20-23] Next 2 waypoints (relative to follower): dx1/50, dy1/50, dx2/50, dy2/50
  [24]    Current leader waypoint index / 6.0
  [25]    Leader detected in sonar sector (0 or 1)
  [26-39] Sonar: 14 sectors × min_range/15.0

Leader state machine:
  INIT_HANDSHAKE → MOVE_TO_WAYPOINT → WAIT_FOR_FOLLOWER →
  SYNC_AT_WAYPOINT → ADVANCE_WAYPOINT → MISSION_DONE

Message types:
  route_init: leader → follower once at reset, full waypoint list
  route_ack:  follower → leader, confirms receipt
  sync:       leader → follower at each waypoint stop, with forecast
  sync_ack:   follower → leader, confirms position + formation_error
"""

from __future__ import annotations

import math
import random
import threading
import time
from enum import Enum, auto
from typing import Optional

import numpy as np
import subprocess

import gymnasium as gym
from gymnasium import spaces

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

WAYPOINTS: list[tuple[float, float]] = [
    (6.27,  0.60),
    (11.27, 0.60),
    (16.27, 0.60),
    (21.27, 0.60),
    (26.27, 0.60),
    (31.27, 0.60),
    (36.27, 0.60),
]

_GOAL_Z          = -90.0
_LEADER_START_X  =   6.27
_LEADER_START_Y  =   0.60
_FOLLOWER_START_X =  6.23
_FOLLOWER_START_Y =  3.60
_LATERAL_OFFSET_Y =  3.0   # ideal follower y = leader y + 3.0 m

_N_SONAR_SECTORS = 14      # 360/14 ≈ 25.7° per sector
_SONAR_MAX_RANGE = 15.0    # m — normalisation constant


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _yaw_from_quat(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _wrap(a: float) -> float:
    while a >  math.pi: a -= 2.0 * math.pi
    while a < -math.pi: a += 2.0 * math.pi
    return a


def _set_gz_pose(model: str, x: float, y: float, z: float,
                 world: str = "oceans_waves") -> None:
    req = (f'name: "{model}" '
           f'position {{ x: {x} y: {y} z: {z} }} '
           f'orientation {{ x: 0 y: 0 z: 0 w: 1 }}')
    cmd = ["gz", "service",
           "-s", f"/world/{world}/set_pose",
           "--reqtype", "gz.msgs.Pose",
           "--reptype", "gz.msgs.Boolean",
           "--timeout", "2000",
           "--req", req]
    try:
        subprocess.run(cmd, timeout=3.0, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# Acoustic Modem
# ══════════════════════════════════════════════════════════════════════════════

class AcousticModem:
    """
    Simulates an underwater acoustic modem channel with packet loss,
    latency and rate limiting. Thread-safe.
    """

    def __init__(
        self,
        latency_min:  float = 0.05,
        latency_max:  float = 0.50,
        drop_prob:    float = 0.10,
        max_rate_hz:  float = 2.0,
    ):
        self.latency_min   = latency_min
        self.latency_max   = latency_max
        self.drop_prob     = drop_prob
        self._min_interval = 1.0 / max(max_rate_hz, 1e-6)
        self._lock                    = threading.Lock()
        self._buffer: Optional[dict]  = None
        self._last_send_time          = 0.0

    def send(self, payload: dict) -> bool:
        now = time.time()
        if now - self._last_send_time < self._min_interval:
            return False
        self._last_send_time = now
        if random.random() < self.drop_prob:
            return False
        delay = random.uniform(self.latency_min, self.latency_max)
        p = payload.copy()
        threading.Timer(delay, self._deliver, args=[p, now]).start()
        return True

    def _deliver(self, payload: dict, send_time: float) -> None:
        with self._lock:
            self._buffer = payload
            self._buffer["send_time"]    = send_time
            self._buffer["receive_time"] = time.time()

    def receive(self) -> Optional[dict]:
        with self._lock:
            return self._buffer.copy() if self._buffer is not None else None

    def clear(self) -> None:
        with self._lock:
            self._buffer = None


# ══════════════════════════════════════════════════════════════════════════════
# Leader state machine states
# ══════════════════════════════════════════════════════════════════════════════

class LeaderState(Enum):
    INIT_HANDSHAKE  = auto()
    MOVE_TO_WAYPOINT = auto()
    WAIT_FOR_FOLLOWER = auto()
    SYNC_AT_WAYPOINT = auto()
    ADVANCE_WAYPOINT = auto()
    MISSION_DONE     = auto()


# ══════════════════════════════════════════════════════════════════════════════
# ROS2 Node
# ══════════════════════════════════════════════════════════════════════════════

class _FormationNodeV2(Node):
    """
    ROS2 Node: subscribes to both AUV odometries + follower sonar.
    Publishes cmd_vel to both AUVs.
    Thread-safe access to leader pose via _leader_lock.
    """

    def __init__(self):
        super().__init__("formation_gym_node_v2")

        self._leader_lock = threading.Lock()

        # Leader state (lock-protected)
        self._lx = self._ly = self._lz = 0.0
        self._lyaw = 0.0
        self._lvx  = self._lvy = 0.0   # estimated velocity
        self.leader_have_odom = False

        # Follower state (main-thread only)
        self.follower_x   = self.follower_y   = self.follower_z  = 0.0
        self.follower_yaw = 0.0
        self.follower_have_odom  = False
        self.follower_sonar_ranges: list[float] = []
        self.follower_have_sonar  = False

        # Publishers
        self._leader_pub   = self.create_publisher(
            Twist, "/model/bluerov2_leader/cmd_vel",   1)
        self._follower_pub = self.create_publisher(
            Twist, "/model/bluerov2_follower/cmd_vel", 1)

        # Subscribers
        self.create_subscription(
            Odometry,  "/model/bluerov2_leader/odometry",
            self._leader_odom_cb, 1)
        self.create_subscription(
            Odometry,  "/model/bluerov2_follower/odometry",
            self._follower_odom_cb, 1)
        self.create_subscription(
            LaserScan, "/model/bluerov2_follower/scanning_sonar",
            self._follower_sonar_cb, 1)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _leader_odom_cb(self, msg: Odometry) -> None:
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        with self._leader_lock:
            self._lx   = msg.pose.pose.position.x
            self._ly   = msg.pose.pose.position.y
            self._lz   = msg.pose.pose.position.z
            self._lyaw = _yaw_from_quat(msg.pose.pose.orientation)
            self._lvx  = vx
            self._lvy  = vy
            self.leader_have_odom = True

    def _follower_odom_cb(self, msg: Odometry) -> None:
        self.follower_x   = msg.pose.pose.position.x
        self.follower_y   = msg.pose.pose.position.y
        self.follower_z   = msg.pose.pose.position.z
        self.follower_yaw = _yaw_from_quat(msg.pose.pose.orientation)
        self.follower_have_odom = True

    def _follower_sonar_cb(self, msg: LaserScan) -> None:
        self.follower_sonar_ranges = list(msg.ranges)
        self.follower_have_sonar   = True

    # ── Thread-safe leader pose access ────────────────────────────────────────

    def get_leader_pose(self) -> tuple[float, float, float, float, float, float]:
        """Returns (x, y, z, yaw, vx, vy) of leader."""
        with self._leader_lock:
            return (self._lx, self._ly, self._lz,
                    self._lyaw, self._lvx, self._lvy)

    # ── Command helpers ────────────────────────────────────────────────────────

    def send_leader_cmd(self, surge: float, yaw: float, heave: float = 0.0) -> None:
        cmd = Twist()
        cmd.linear.x  = float(surge)
        cmd.linear.z  = float(heave)
        cmd.angular.z = float(yaw)
        self._leader_pub.publish(cmd)

    def send_follower_cmd(self, surge: float, yaw: float, heave: float = 0.0) -> None:
        cmd = Twist()
        cmd.linear.x  = float(surge)
        cmd.linear.z  = float(heave)
        cmd.angular.z = float(yaw)
        self._follower_pub.publish(cmd)

    def send_all_stop(self) -> None:
        self.send_leader_cmd(0.0, 0.0)
        self.send_follower_cmd(0.0, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# FormationEnvV2
# ══════════════════════════════════════════════════════════════════════════════

class FormationEnvV2(gym.Env):
    """
    Multi-AUV Formation environment V2.

    Leader uses a 7-waypoint state machine with sync stops.
    Follower (RL agent) must detect leader via sonar + acoustic modem
    and maintain a 3m lateral offset formation.
    """

    metadata = {"render_modes": ["human"]}

    _MAX_SURGE = 0.40
    _MAX_YAW   = 0.40
    _MAX_HEAVE = 0.15

    _LEADER_MAX_SURGE = 0.20   # m/s — hard cap

    def __init__(
        self,
        goal_x:               float = 36.27,
        goal_y:               float =  0.60,
        goal_z:               float = _GOAL_Z,
        lateral_offset_y:     float = _LATERAL_OFFSET_Y,
        max_steps:            int   = 500,
        step_duration:        float = 0.3,
        acoustic_drop_prob:   float = 0.10,
        acoustic_latency_max: float = 0.30,
        render_mode:          Optional[str] = None,
    ):
        super().__init__()

        self.goal_x           = goal_x
        self.goal_y           = goal_y
        self.goal_z           = goal_z
        self.lateral_offset_y = lateral_offset_y
        self.max_steps        = max_steps
        self.step_dur         = step_duration
        self.render_mode      = render_mode

        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(40,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,),  dtype=np.float32)

        # Bidirectional acoustic modems
        self._leader_modem = AcousticModem(
            latency_min=0.05,
            latency_max=acoustic_latency_max,
            drop_prob=acoustic_drop_prob,
            max_rate_hz=2.0,
        )
        self._follower_modem = AcousticModem(
            latency_min=0.05,
            latency_max=acoustic_latency_max,
            drop_prob=acoustic_drop_prob,
            max_rate_hz=0.5,
        )

        # Episode state
        self._step_count     = 0
        self._episode        = 0
        self._prev_dist_goal = None
        self._handshake_ok   = False
        self._wps_completed  = 0

        # Known waypoints sent by leader (updated when route_init received)
        self._known_waypoints: list[tuple[float, float]] = list(WAYPOINTS)

        # Leader thread
        self._leader_running = False
        self._leader_thread: Optional[threading.Thread] = None
        self._leader_state   = LeaderState.INIT_HANDSHAKE
        self._leader_wp_idx  = 0

        # Last acoustic packet data for dead reckoning
        self._last_acoustic_t  = 0.0
        self._last_lx          = _LEADER_START_X
        self._last_ly          = _LEADER_START_Y
        self._last_lz          = goal_z
        self._last_lyaw        = 0.0
        self._last_lsurge      = 0.0
        self._last_lyaw_rate   = 0.0
        self._last_wp_idx      = 0

        # ROS2
        if not rclpy.ok():
            rclpy.init()
        self._node     = _FormationNodeV2()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)

        print(f"[FormationEnvV2] obs=40  action=3  max_steps={max_steps}")
        print(f"[FormationEnvV2] drop={acoustic_drop_prob*100:.0f}%  "
              f"latency_max={acoustic_latency_max*1000:.0f}ms  "
              f"step_dur={step_duration}s")

    # ══════════════════════════════════════════════════════════════════════════
    # Gymnasium API
    # ══════════════════════════════════════════════════════════════════════════

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._episode   += 1
        self._step_count = 0
        self._prev_dist_goal = None
        self._handshake_ok   = False
        self._wps_completed  = 0
        self._last_acoustic_t = 0.0
        self._known_waypoints = list(WAYPOINTS)

        # 1. Stop leader thread and both AUVs
        self._stop_leader_thread()
        self._node.send_all_stop()

        # 2. Teleport both AUVs
        _set_gz_pose("bluerov2_leader",   _LEADER_START_X,   _LEADER_START_Y,   _GOAL_Z)
        _set_gz_pose("bluerov2_follower", _FOLLOWER_START_X, _FOLLOWER_START_Y, _GOAL_Z)
        time.sleep(2.0)

        # 3. Clear both modems, reset episode state
        self._leader_modem.clear()
        self._follower_modem.clear()
        self._node.leader_have_odom   = False
        self._node.follower_have_odom = False
        self._leader_wp_idx = 0
        self._last_wp_idx   = 0
        self._last_lx       = _LEADER_START_X
        self._last_ly       = _LEADER_START_Y
        self._last_lz       = self.goal_z
        self._last_lyaw     = 0.0
        self._last_lsurge   = 0.0

        # 4. Start leader thread
        self._start_leader_thread()

        # 5. Spin until odom arrives from both AUVs
        self._spin_until_both_odom(timeout=6.0)

        # 6. HANDSHAKE: wait for route_init from leader
        print(f"[Ep{self._episode}] HANDSHAKE ...", end=" ", flush=True)
        handshake_deadline = time.time() + 5.0
        self._handshake_ok = False
        while time.time() < handshake_deadline:
            self._executor.spin_once(timeout_sec=0.05)
            pkt = self._leader_modem.receive()
            if pkt is not None and pkt.get("type") == "route_init":
                self._known_waypoints = [tuple(w) for w in pkt.get("waypoints", WAYPOINTS)]
                # Send route_ack
                self._follower_modem.send({
                    "type": "route_ack",
                    "fx": self._node.follower_x,
                    "fy": self._node.follower_y,
                    "fz": self._node.follower_z,
                    "t":  time.time(),
                })
                self._handshake_ok = True
                self._update_acoustic_from_packet(pkt)
                break
        print("[HANDSHAKE OK]" if self._handshake_ok else "[HANDSHAKE TIMEOUT]")

        # 7. WARMSTART: follower drives forward 2s to approach formation slot
        warmstart_deadline = time.time() + 5.0
        while time.time() < warmstart_deadline:
            self._node.send_follower_cmd(0.5, 0.0)
            self._executor.spin_once(timeout_sec=0.05)
        self._node.send_follower_cmd(0.0, 0.0)

        obs  = self._get_obs()
        lx, ly, lz, *_ = self._node.get_leader_pose()
        info = {
            "episode":         self._episode,
            "waypoints":       self._known_waypoints,
            "current_wp":      self._leader_wp_idx,
            "handshake_success": self._handshake_ok,
            "leader_pos":      (lx, ly, lz),
            "follower_pos":    (self._node.follower_x,
                                self._node.follower_y,
                                self._node.follower_z),
        }
        return obs, info

    def step(self, action: np.ndarray):
        self._step_count += 1

        # 1. Publish follower action
        surge = float(action[0]) * self._MAX_SURGE
        yaw   = float(action[1]) * self._MAX_YAW
        heave = float(action[2]) * self._MAX_HEAVE
        self._node.send_follower_cmd(surge, yaw, heave)

        # 2. Follower sends status continuously (every ~2s, rate-limited)
        self._follower_modem.send({
            "type": "follower_status",
            "fx": self._node.follower_x,
            "fy": self._node.follower_y,
            "fz": self._node.follower_z,
            "t":  time.time(),
        })

        # 3. Spin executor for step_duration
        deadline = time.time() + self.step_dur
        while time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.02)

        # 4. Consume latest acoustic packet
        pkt = self._leader_modem.receive()
        if pkt is not None:
            self._update_acoustic_from_packet(pkt)

        # 5. Compute state
        obs = self._get_obs()

        fx, fy, fz = (self._node.follower_x,
                      self._node.follower_y,
                      self._node.follower_z)
        lx, ly, lz, *_ = self._node.get_leader_pose()

        pred_x, pred_y, pred_z = self._dead_reckoning()
        ideal_x = pred_x
        ideal_y = pred_y + self.lateral_offset_y
        ideal_z = pred_z

        form_err   = math.sqrt((fx - ideal_x)**2 + (fy - ideal_y)**2 + (fz - ideal_z)**2)
        dist_goal  = math.sqrt((self.goal_x - fx)**2 + (self.goal_y - fy)**2)
        sonar_bins = self._get_sonar_bins()
        sonar_min  = float(np.min(sonar_bins)) * _SONAR_MAX_RANGE
        actual_dist = math.sqrt((fx - lx)**2 + (fy - ly)**2)

        # 6. Reward
        r_formation = -form_err * 2.0
        r_progress  = ((self._prev_dist_goal - dist_goal) * 1.5
                       if self._prev_dist_goal is not None else 0.0)
        r_depth     = -abs(fz - ideal_z) * 0.5
        r_time      = -0.05
        r_tight     =  2.0 if form_err < 1.0 else 0.0

        r_collision = -20.0 if actual_dist < 1.0 else 0.0

        # Sonar detection bonus
        bearing_to_leader = _wrap(math.atan2(ly - fy, lx - fx) - self._node.follower_yaw)
        sector_angle = 2.0 * math.pi / _N_SONAR_SECTORS
        expected_sec = int((bearing_to_leader + math.pi) / sector_angle) % _N_SONAR_SECTORS
        sonar_at_leader = float(sonar_bins[expected_sec]) * _SONAR_MAX_RANGE
        if actual_dist > 0.5 and sonar_at_leader < actual_dist + 1.5:
            r_sonar = 0.5
        else:
            r_sonar = 0.0

        reward = r_formation + r_progress + r_depth + r_time + r_tight + r_collision + r_sonar
        self._prev_dist_goal = dist_goal

        # 7. Termination
        terminated = False
        truncated  = False
        status     = None

        if actual_dist < 1.0:
            reward    += -50.0
            terminated = True
            status     = "KOLLISION"
        elif (self._wps_completed >= 1
              and dist_goal < 2.0
              and form_err < 3.0
              and self._handshake_ok):
            reward    += 150.0
            terminated = True
            status     = "ERFOLG"
        elif self._step_count >= self.max_steps:
            reward   += -10.0
            truncated = True
            status    = "TIMEOUT"

        if terminated or truncated:
            self._node.send_follower_cmd(0.0, 0.0)
            print(
                f"  [Ep{self._episode:4d}|Schritt{self._step_count:4d}] "
                f"{status:<10}  dist_goal={dist_goal:.1f}m  "
                f"form_err={form_err:.2f}m  "
                f"handshake={'OK' if self._handshake_ok else 'FAIL'}  "
                f"wps_completed={self._wps_completed}/6  "
                f"reward={reward:.1f}"
            )

        info = {
            "step":          self._step_count,
            "dist_goal":     dist_goal,
            "form_err":      form_err,
            "actual_dist":   actual_dist,
            "sonar_min":     sonar_min,
            "data_age":      time.time() - self._last_acoustic_t if self._last_acoustic_t > 0 else 10.0,
            "wps_completed": self._wps_completed,
            "lx": lx, "ly": ly, "fz": fz,
            "fx": fx, "fy": fy,
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self._stop_leader_thread()
        try:
            self._node.send_all_stop()
            self._executor.shutdown(wait=False)
            self._node.destroy_node()
        except Exception:
            pass

    def render(self) -> None:
        pass

    # ══════════════════════════════════════════════════════════════════════════
    # Observation
    # ══════════════════════════════════════════════════════════════════════════

    def _get_obs(self) -> np.ndarray:
        self._executor.spin_once(timeout_sec=0.02)

        fx   = self._node.follower_x
        fy   = self._node.follower_y
        fz   = self._node.follower_z
        fyaw = self._node.follower_yaw

        pred_x, pred_y, pred_z = self._dead_reckoning()
        data_age = time.time() - self._last_acoustic_t if self._last_acoustic_t > 0 else 10.0

        ideal_y    = pred_y + self.lateral_offset_y
        form_err_x = pred_x - fx
        form_err_y = ideal_y - fy
        form_err_z = pred_z  - fz
        form_err_3d = math.sqrt(form_err_x**2 + form_err_y**2 + form_err_z**2)

        dist_goal = math.sqrt((self.goal_x - fx)**2 + (self.goal_y - fy)**2)

        bearing_to_leader = _wrap(
            math.atan2(pred_y - fy, pred_x - fx) - fyaw)

        sonar_bins = self._get_sonar_bins()

        # Leader detected in expected sonar sector
        sector_angle = 2.0 * math.pi / _N_SONAR_SECTORS
        expected_sec = int((bearing_to_leader + math.pi) / sector_angle) % _N_SONAR_SECTORS
        pred_dist = math.sqrt((pred_x - fx)**2 + (pred_y - fy)**2)
        sonar_val  = float(sonar_bins[expected_sec]) * _SONAR_MAX_RANGE
        leader_detected = 1.0 if sonar_val < pred_dist + 1.5 else 0.0

        # Next 2 upcoming waypoints (relative to follower, capped at 50m)
        wp_ahead = self._known_waypoints[self._last_wp_idx + 1:self._last_wp_idx + 3]
        while len(wp_ahead) < 2:
            wp_ahead.append((self.goal_x, self.goal_y))
        wp1_dx = (wp_ahead[0][0] - fx) / 50.0
        wp1_dy = (wp_ahead[0][1] - fy) / 50.0
        wp2_dx = (wp_ahead[1][0] - fx) / 50.0
        wp2_dy = (wp_ahead[1][1] - fy) / 50.0

        obs = np.array([
            # [0-4] own state
            fx   / 100.0,
            fy   / 100.0,
            fz   / 100.0,
            math.sin(fyaw),
            math.cos(fyaw),
            # [5-7] goal
            (self.goal_x - fx) / 100.0,
            (self.goal_y - fy) / 100.0,
            dist_goal / 100.0,
            # [8-15] leader acoustic
            pred_x / 100.0,
            pred_y / 100.0,
            pred_z / 100.0,
            math.sin(self._last_lyaw),
            math.cos(self._last_lyaw),
            min(data_age / 10.0, 1.0),
            np.clip(self._last_lsurge / 0.5, -1.0, 1.0),
            np.clip(bearing_to_leader / math.pi, -1.0, 1.0),
            # [16-19] formation error
            np.clip(form_err_x / 10.0, -1.0, 1.0),
            np.clip(form_err_y / 10.0, -1.0, 1.0),
            np.clip(form_err_z / 10.0, -1.0, 1.0),
            np.clip(form_err_3d / 10.0, 0.0, 1.0),
            # [20-23] next 2 waypoints relative
            np.clip(wp1_dx, -1.0, 1.0),
            np.clip(wp1_dy, -1.0, 1.0),
            np.clip(wp2_dx, -1.0, 1.0),
            np.clip(wp2_dy, -1.0, 1.0),
            # [24] current waypoint index
            self._last_wp_idx / 6.0,
            # [25] leader detected in sonar
            leader_detected,
            # [26-39] sonar sectors
            *sonar_bins,
        ], dtype=np.float32)

        return np.clip(obs, -1.0, 1.0)

    # ══════════════════════════════════════════════════════════════════════════
    # Dead reckoning
    # ══════════════════════════════════════════════════════════════════════════

    def _dead_reckoning(self) -> tuple[float, float, float]:
        """Predicts current leader position using last acoustic packet."""
        if self._last_acoustic_t <= 0.0:
            fx = self._node.follower_x
            fy = self._node.follower_y
            return fx, fy - self.lateral_offset_y, self.goal_z

        dt = time.time() - self._last_acoustic_t
        dt = min(dt, 5.0)   # cap extrapolation
        pred_x = self._last_lx + self._last_lsurge * math.cos(self._last_lyaw) * dt
        pred_y = self._last_ly + self._last_lsurge * math.sin(self._last_lyaw) * dt
        return pred_x, pred_y, self._last_lz

    def _update_acoustic_from_packet(self, pkt: dict) -> None:
        """Updates internal dead-reckoning state from a received leader packet."""
        self._last_lx     = float(pkt.get("lx",    self._last_lx))
        self._last_ly     = float(pkt.get("ly",    self._last_ly))
        self._last_lz     = float(pkt.get("lz",    self._last_lz))
        self._last_lyaw   = float(pkt.get("lyaw",  self._last_lyaw))
        self._last_lsurge = float(pkt.get("surge", self._last_lsurge))
        self._last_wp_idx = int(pkt.get("wp_index", self._last_wp_idx))
        self._last_acoustic_t = pkt.get("receive_time", time.time())
        wps = pkt.get("waypoints")
        if wps:
            self._known_waypoints = [tuple(w) for w in wps]

    # ══════════════════════════════════════════════════════════════════════════
    # Sonar
    # ══════════════════════════════════════════════════════════════════════════

    def _get_sonar_bins(self) -> np.ndarray:
        """Divides 360° scan into _N_SONAR_SECTORS sectors, returns normalised min range."""
        bins  = np.ones(_N_SONAR_SECTORS, dtype=np.float32)
        rngs  = self._node.follower_sonar_ranges
        if not self._node.follower_have_sonar or not rngs:
            return bins
        n        = len(rngs)
        bin_size = max(1, n // _N_SONAR_SECTORS)
        for b in range(_N_SONAR_SECTORS):
            s   = b * bin_size
            e   = min(s + bin_size, n)
            seg = [r for r in rngs[s:e]
                   if not math.isnan(r) and not math.isinf(r)
                   and 0.6 < r <= _SONAR_MAX_RANGE]
            if seg:
                bins[b] = min(seg) / _SONAR_MAX_RANGE
        return np.clip(bins, 0.0, 1.0)

    # ══════════════════════════════════════════════════════════════════════════
    # Leader controller thread
    # ══════════════════════════════════════════════════════════════════════════

    def _start_leader_thread(self) -> None:
        self._leader_running = True
        self._leader_state   = LeaderState.INIT_HANDSHAKE
        self._leader_wp_idx  = 0
        self._leader_thread  = threading.Thread(
            target=self._leader_loop, daemon=True, name="leader_v2")
        self._leader_thread.start()

    def _stop_leader_thread(self) -> None:
        self._leader_running = False
        if self._leader_thread is not None and self._leader_thread.is_alive():
            self._leader_thread.join(timeout=2.0)
        self._leader_thread = None

    def _leader_loop(self) -> None:
        """
        Leader state machine running at ~10 Hz in a background thread.

        States:
          INIT_HANDSHAKE   → send route_init, wait for route_ack
          MOVE_TO_WAYPOINT → P-controller toward WAYPOINTS[wp_idx]
          WAIT_FOR_FOLLOWER → stop if follower > 5m behind
          SYNC_AT_WAYPOINT → arrived: send sync, wait for sync_ack or timeout
          ADVANCE_WAYPOINT → increment wp_idx → MOVE or DONE
          MISSION_DONE     → hold position
        """
        state      = LeaderState.INIT_HANDSHAKE
        wp_idx     = 0        # index into WAYPOINTS (starts at 0 = spawn)
        sync_sent  = False
        sync_t     = 0.0      # time when sync was last sent
        handshake_t = time.time()

        while self._leader_running:
            lx, ly, lz, lyaw, lvx, lvy = self._node.get_leader_pose()

            # ── INIT_HANDSHAKE ─────────────────────────────────────────────────
            if state == LeaderState.INIT_HANDSHAKE:
                self._node.send_leader_cmd(0.0, 0.0)
                if time.time() - handshake_t < 0.2:
                    # Send route_init once
                    self._leader_modem.send({
                        "type":      "route_init",
                        "waypoints": WAYPOINTS,
                        "lx": lx, "ly": ly, "lz": lz, "lyaw": lyaw,
                        "surge": 0.0,
                        "wp_index": 0,
                        "t": time.time(),
                    })
                # Check for route_ack
                pkt = self._follower_modem.receive()
                if pkt is not None and pkt.get("type") == "route_ack":
                    wp_idx = 1   # start driving toward WP1
                    state  = LeaderState.MOVE_TO_WAYPOINT
                elif time.time() - handshake_t > 5.0:
                    # Timeout → proceed anyway
                    wp_idx = 1
                    state  = LeaderState.MOVE_TO_WAYPOINT

            # ── MOVE_TO_WAYPOINT ───────────────────────────────────────────────
            elif state == LeaderState.MOVE_TO_WAYPOINT:
                if wp_idx >= len(WAYPOINTS):
                    state = LeaderState.MISSION_DONE
                    continue

                target_x, target_y = WAYPOINTS[wp_idx]
                dx   = target_x - lx
                dy   = target_y - ly
                dist = math.sqrt(dx * dx + dy * dy)

                # Check if follower is too far behind → wait
                fx = self._node.follower_x
                fy = self._node.follower_y
                follower_dist = math.sqrt((fx - lx)**2 + (fy - ly)**2)
                if follower_dist > 5.0:
                    state = LeaderState.WAIT_FOR_FOLLOWER
                    continue

                if dist > 1.5:
                    desired_yaw = math.atan2(dy, dx)
                    yaw_err     = _wrap(desired_yaw - lyaw)
                    surge       = min(0.3 * dist, self._LEADER_MAX_SURGE)
                    yaw_cmd     = max(-0.4, min(0.4, 1.5 * yaw_err))
                    self._node.send_leader_cmd(surge, yaw_cmd)
                    # Broadcast position continuously
                    self._leader_modem.send({
                        "type":     "route_init",   # reuse type for dead-reckoning updates
                        "lx": lx, "ly": ly, "lz": lz, "lyaw": lyaw,
                        "surge":    surge,
                        "wp_index": wp_idx,
                        "waypoints": WAYPOINTS[wp_idx:],
                        "t": time.time(),
                    })
                else:
                    # Arrived at waypoint
                    self._node.send_leader_cmd(0.0, 0.0)
                    sync_sent  = False
                    sync_t     = time.time()
                    state      = LeaderState.SYNC_AT_WAYPOINT

            # ── WAIT_FOR_FOLLOWER ──────────────────────────────────────────────
            elif state == LeaderState.WAIT_FOR_FOLLOWER:
                self._node.send_leader_cmd(0.0, 0.0)
                fx = self._node.follower_x
                fy = self._node.follower_y
                follower_dist = math.sqrt((fx - lx)**2 + (fy - ly)**2)
                if follower_dist <= 5.0:
                    state = LeaderState.MOVE_TO_WAYPOINT

            # ── SYNC_AT_WAYPOINT ───────────────────────────────────────────────
            elif state == LeaderState.SYNC_AT_WAYPOINT:
                self._node.send_leader_cmd(0.0, 0.0)

                if not sync_sent:
                    forecast = [
                        {"t": dt,
                         "x": lx + self._LEADER_MAX_SURGE * math.cos(lyaw) * dt,
                         "y": ly + self._LEADER_MAX_SURGE * math.sin(lyaw) * dt}
                        for dt in [1.0, 2.0, 3.0]
                    ]
                    self._leader_modem.send({
                        "type":      "sync",
                        "lx": lx, "ly": ly, "lz": lz, "lyaw": lyaw,
                        "surge":     0.0,
                        "wp_index":  wp_idx,
                        "waypoints": WAYPOINTS[wp_idx + 1:],
                        "forecast":  forecast,
                        "t": time.time(),
                    })
                    sync_sent = True

                # Check for sync_ack from follower
                pkt = self._follower_modem.receive()
                sync_ack_ok = False
                if pkt is not None and pkt.get("type") == "sync_ack":
                    fx_ack = float(pkt.get("fx", 1e9))
                    fy_ack = float(pkt.get("fy", 1e9))
                    dist_f = math.sqrt((fx_ack - lx)**2 + (fy_ack - ly)**2)
                    if dist_f < 8.0:
                        sync_ack_ok = True

                if sync_ack_ok or (time.time() - sync_t > 10.0):
                    state = LeaderState.ADVANCE_WAYPOINT

            # ── ADVANCE_WAYPOINT ───────────────────────────────────────────────
            elif state == LeaderState.ADVANCE_WAYPOINT:
                self._wps_completed = wp_idx
                self._leader_wp_idx = wp_idx
                wp_idx += 1
                if wp_idx >= len(WAYPOINTS):
                    state = LeaderState.MISSION_DONE
                else:
                    state = LeaderState.MOVE_TO_WAYPOINT

            # ── MISSION_DONE ───────────────────────────────────────────────────
            elif state == LeaderState.MISSION_DONE:
                self._node.send_leader_cmd(0.0, 0.0)
                self._leader_modem.send({
                    "type":     "sync",
                    "lx": lx, "ly": ly, "lz": lz, "lyaw": lyaw,
                    "surge":    0.0,
                    "wp_index": len(WAYPOINTS) - 1,
                    "waypoints": [],
                    "forecast":  [],
                    "t": time.time(),
                })

            time.sleep(0.1)   # 10 Hz

    # ══════════════════════════════════════════════════════════════════════════
    # Utilities
    # ══════════════════════════════════════════════════════════════════════════

    def _spin_until_both_odom(self, timeout: float = 6.0) -> None:
        self._node.leader_have_odom   = False
        self._node.follower_have_odom = False
        deadline = time.time() + timeout
        while time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.1)
            if self._node.leader_have_odom and self._node.follower_have_odom:
                return
        missing = (["Leader"]   if not self._node.leader_have_odom   else []) + \
                  (["Follower"] if not self._node.follower_have_odom  else [])
        print(f"[FormationEnvV2] WARNUNG: Odom-Timeout {missing} — "
              "läuft spawn_formation.launch.py?")
