"""
environment_formation.py — Multi-AUV Formation Gymnasium Environment
=====================================================================
Zwei BlueROV2 fahren in Formation von (0,0,-90) nach (30,0,-90).
  Leader:   autonom via eingebetteten P-Regler (Background-Thread, 10 Hz)
  Follower: von RL-Agent gesteuert

Akustische Kommunikation simuliert mit:
  - Paketverlust (10 %), Latenz (50–500 ms), Ratenbegrenzung (0.5 Hz)
  - Follower empfängt verzögerte Leader-Pakete und schätzt Position per Dead Reckoning

Observation (Box, 30 floats, geclampt auf [-1, 1]):
  [0-4]   Follower-Pose (x/100, y/100, z/100, sin/cos yaw)
  [5-7]   Vektor Follower → Ziel (normiert)
  [8-11]  Formationsfehler XYZ + 3D-Fehler zum Ideal-Slot
  [12-19] Prädizierte Leader-Pose + Datenverzögerung + Leader-Geschwindigkeit
  [20-27] Follower-Sonar (8 × 45°-Bins)
  [28-29] Tatsächlicher Abstand Leader ↔ Follower (Odometry)

Action (Box, 3 floats, [-1, +1]):
  [0] surge × 0.5 → /model/bluerov2_follower/cmd_vel linear.x
  [1] yaw   × 0.5 → angular.z
  [2] heave × 0.2 → linear.z
"""

from __future__ import annotations

import math
import random
import threading
import time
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
# Hilfsfunktionen
# ══════════════════════════════════════════════════════════════════════════════

def _yaw_from_quat(q) -> float:
    """Extrahiert den Yaw-Winkel aus einem ROS2-Quaternion."""
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _wrap_angle(a: float) -> float:
    """Normalisiert einen Winkel auf (-π, π]."""
    while a >  math.pi: a -= 2.0 * math.pi
    while a < -math.pi: a += 2.0 * math.pi
    return a


def _set_gz_pose(model: str, x: float, y: float, z: float,
                 world: str = "oceans_waves") -> None:
    """Teleportiert ein Gazebo-Modell via gz service (blockiert max. 3 s)."""
    req = (
        f'name: "{model}" '
        f'position {{ x: {x} y: {y} z: {z} }} '
        f'orientation {{ x: 0 y: 0 z: 0 w: 1 }}'
    )
    cmd = [
        "gz", "service",
        "-s", f"/world/{world}/set_pose",
        "--reqtype", "gz.msgs.Pose",
        "--reptype", "gz.msgs.Boolean",
        "--timeout", "2000",
        "--req", req,
    ]
    try:
        subprocess.run(cmd, timeout=3.0, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# Akustisches Modem (Python-Klasse, kein ROS-Node)
# ══════════════════════════════════════════════════════════════════════════════

class AcousticModem:
    """
    Simuliert ein Unterwasser-Akustikmodem mit:
      - Paketverlust (drop_prob)
      - Übertragungsverzögerung (latency_min … latency_max)
      - Senderate-Begrenzung (max_rate_hz)

    Thread-sicher: send() kann aus beliebigen Threads aufgerufen werden.
    """

    def __init__(
        self,
        latency_min:  float = 0.05,
        latency_max:  float = 0.50,
        drop_prob:    float = 0.10,
        max_rate_hz:  float = 0.50,
    ):
        self.latency_min  = latency_min
        self.latency_max  = latency_max
        self.drop_prob    = drop_prob
        self._min_interval = 1.0 / max(max_rate_hz, 1e-6)

        self._lock           = threading.Lock()
        self._buffer: Optional[dict] = None
        self._last_send_time = 0.0

    def send(self, payload: dict) -> None:
        """
        Sendet ein Paket.
        Gibt sofort zurück — Zustellung erfolgt verzögert in einem Timer-Thread.
        """
        now = time.time()

        # Ratenbegrenzung
        if now - self._last_send_time < self._min_interval:
            return

        self._last_send_time = now

        # Paketverlust simulieren
        if random.random() < self.drop_prob:
            return

        # Verzögerte Zustellung via Timer
        delay = random.uniform(self.latency_min, self.latency_max)
        p     = payload.copy()
        threading.Timer(delay, self._deliver, args=[p, now]).start()

    def _deliver(self, payload: dict, send_time: float) -> None:
        """Wird im Timer-Thread aufgerufen — speichert das empfangene Paket."""
        with self._lock:
            self._buffer = payload
            self._buffer["send_time"]    = send_time
            self._buffer["receive_time"] = time.time()

    def receive(self) -> Optional[dict]:
        """Gibt das zuletzt empfangene Paket zurück, oder None falls noch keines."""
        with self._lock:
            return self._buffer.copy() if self._buffer is not None else None

    def clear(self) -> None:
        """Löscht den Paketpuffer (bei Episode-Reset aufrufen)."""
        with self._lock:
            self._buffer = None


# ══════════════════════════════════════════════════════════════════════════════
# Interner ROS2-Node
# ══════════════════════════════════════════════════════════════════════════════

class _FormationNode(Node):
    """
    ROS2-Node für die Formation: abonniert beide AUVs, steuert beide cmd_vel.
    Callback-Daten werden mit _leader_lock gegen den Leader-Controller-Thread gesichert.
    """

    def __init__(self):
        super().__init__("formation_gym_node")

        # ── Zustandsspeicher ──────────────────────────────────────────────────
        self._leader_lock = threading.Lock()

        # Leader (durch Lock geschützt)
        self._lx = self._ly = self._lz = 0.0
        self._lyaw = 0.0
        self.leader_have_odom = False

        # Follower (nur vom Haupt-Thread gelesen → kein Lock nötig)
        self.follower_x  = self.follower_y  = self.follower_z  = 0.0
        self.follower_yaw = 0.0
        self.follower_have_odom  = False
        self.follower_sonar_ranges: list[float] = []
        self.follower_have_sonar  = False

        # ── Publisher ──────────────────────────────────────────────────────────
        self.leader_cmd_pub = self.create_publisher(
            Twist, "/model/bluerov2_leader/cmd_vel", 1)
        self.follower_cmd_pub = self.create_publisher(
            Twist, "/model/bluerov2_follower/cmd_vel", 1)

        # ── Subscriber ────────────────────────────────────────────────────────
        self.create_subscription(
            Odometry, "/model/bluerov2_leader/odometry",   self._leader_odom_cb,   1)
        self.create_subscription(
            Odometry, "/model/bluerov2_follower/odometry", self._follower_odom_cb, 1)
        self.create_subscription(
            LaserScan, "/model/bluerov2_follower/scanning_sonar", self._follower_sonar_cb, 1)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _leader_odom_cb(self, msg: Odometry) -> None:
        with self._leader_lock:
            self._lx   = msg.pose.pose.position.x
            self._ly   = msg.pose.pose.position.y
            self._lz   = msg.pose.pose.position.z
            self._lyaw = _yaw_from_quat(msg.pose.pose.orientation)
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

    # ── Zugriff auf Leader-Pose (thread-safe) ─────────────────────────────────

    def get_leader_pose(self) -> tuple[float, float, float, float]:
        """Gibt (x, y, z, yaw) des Leaders zurück — thread-sicher."""
        with self._leader_lock:
            return self._lx, self._ly, self._lz, self._lyaw

    # ── Befehle senden ────────────────────────────────────────────────────────

    def send_leader_cmd_vel(self, surge: float, yaw: float, heave: float) -> None:
        cmd = Twist()
        cmd.linear.x  = float(surge)
        cmd.linear.z  = float(heave)
        cmd.angular.z = float(yaw)
        self.leader_cmd_pub.publish(cmd)

    def send_follower_cmd_vel(self, surge: float, yaw: float, heave: float) -> None:
        cmd = Twist()
        cmd.linear.x  = float(surge)
        cmd.linear.z  = float(heave)
        cmd.angular.z = float(yaw)
        self.follower_cmd_pub.publish(cmd)

    def send_all_stop(self) -> None:
        """Stoppt beide AUVs sofort."""
        self.send_leader_cmd_vel(0.0, 0.0, 0.0)
        self.send_follower_cmd_vel(0.0, 0.0, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# Formation Gymnasium Environment
# ══════════════════════════════════════════════════════════════════════════════

class FormationEnv(gym.Env):
    """
    Multi-AUV Formation-Umgebung für Reinforcement Learning.

    Der Leader wird durch einen eingebetteten P-Regler (Background-Thread)
    autonom von (6.5,0,-90) nach (36.5,0,-90) navigiert.
    Der RL-Agent steuert den Follower, der in Formation (y-Offset +3 m) bleiben soll.
    Kommunikation Leader → Follower läuft über das simulierte AcousticModem.
    """

    metadata = {"render_modes": ["human"]}

    # Follower-Aktionsskalierung
    _MAX_SURGE = 0.5   # m/s
    _MAX_YAW   = 0.5   # rad/s
    _MAX_HEAVE = 0.2   # m/s

    def __init__(
        self,
        goal_x:               float = 36.27,
        goal_y:               float =  0.0,
        goal_z:               float = -90.0,
        lateral_offset_y:     float =  3.0,   # m — Follower seitlicher Abstand vom Leader
        max_steps:            int   = 400,
        step_duration:        float =  0.5,   # s — Dauer einer RL-Aktion
        acoustic_drop_prob:   float =  0.10,
        acoustic_latency_max: float =  0.50,
        render_mode:          Optional[str] = None,
    ):
        super().__init__()

        self.goal_x            = goal_x
        self.goal_y            = goal_y
        self.goal_z            = goal_z
        self.lateral_offset_y  = lateral_offset_y
        self.max_steps         = max_steps
        self.step_dur          = step_duration
        self.render_mode       = render_mode

        # ── Gymnasium Spaces ──────────────────────────────────────────────────
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(30,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,),  dtype=np.float32)

        # ── Akustisches Modem ─────────────────────────────────────────────────
        self._modem = AcousticModem(
            latency_min  = 0.05,
            latency_max  = acoustic_latency_max,
            drop_prob    = acoustic_drop_prob,
            max_rate_hz  = 0.5,
        )

        # ── Episodenzustand ────────────────────────────────────────────────────
        self._step_count     = 0
        self._episode        = 0
        self._prev_dist_goal = None   # Distanz Follower → Ziel im Vorschritt

        # ── Leader-Controller-Thread ───────────────────────────────────────────
        self._leader_running = False
        self._leader_thread:  Optional[threading.Thread] = None

        # ── ROS2 ──────────────────────────────────────────────────────────────
        if not rclpy.ok():
            rclpy.init()
        self._node     = _FormationNode()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)

        print(f"[FormationEnv] Leader: (0,0,-90) → ({goal_x},{goal_y},{goal_z})")
        print(f"[FormationEnv] Follower: offset y=+{lateral_offset_y}m, same depth")
        print(f"[FormationEnv] Acoustic: drop={acoustic_drop_prob*100:.0f}% "
              f"latency=50-{acoustic_latency_max*1000:.0f}ms")
        print(f"[FormationEnv] obs=30 action=3 max_steps={max_steps}")

    # ══════════════════════════════════════════════════════════════════════════
    # Gymnasium API
    # ══════════════════════════════════════════════════════════════════════════

    def reset(self, seed=None, options=None):
        """
        Episoden-Reset:
        1. Leader-Thread stoppen
        2. Beide AUVs anhalten + teleportieren
        3. Modem leeren, Zustand zurücksetzen
        4. Leader-Thread neu starten
        5. 2 s spinnen bis Odom von beiden AUVs eintrifft
        """
        super().reset(seed=seed)

        self._episode    += 1
        self._step_count  = 0
        self._prev_dist_goal = None

        # ── 1. Leader-Thread stoppen ───────────────────────────────────────────
        self._stop_leader_controller()

        # ── 2. Beide AUVs anhalten + teleportieren ────────────────────────────
        self._node.send_all_stop()
        _set_gz_pose("bluerov2_leader",   6.27, 0.60,                   -90.0)
        _set_gz_pose("bluerov2_follower", 6.27, 0.60 + self.lateral_offset_y, -90.0)
        time.sleep(2.0)   # Gazebo braucht etwas um Pose zu übernehmen

        # ── 3. Modem und Odom-Flags zurücksetzen ──────────────────────────────
        self._modem.clear()
        self._node.leader_have_odom   = False
        self._node.follower_have_odom = False

        # ── 4. Leader-Thread starten ───────────────────────────────────────────
        self._start_leader_controller()

        # ── 5. Auf frische Odom von beiden AUVs warten (max. 6 s) ─────────────
        self._spin_until_both_odom(timeout=6.0)

        obs  = self._get_obs()
        info = {
            "episode":  self._episode,
            "goal":     (self.goal_x, self.goal_y, self.goal_z),
            "offset_y": self.lateral_offset_y,
        }
        return obs, info

    def step(self, action: np.ndarray):
        """
        1. Follower-Aktion senden
        2. Simulation für step_dur s laufen lassen
        3. Observation, Reward, Terminierung berechnen
        """
        self._step_count += 1

        # ── Follower-Aktion skalieren und senden ──────────────────────────────
        surge = float(action[0]) * self._MAX_SURGE
        yaw   = float(action[1]) * self._MAX_YAW
        heave = float(action[2]) * self._MAX_HEAVE
        self._node.send_follower_cmd_vel(surge, yaw, heave)

        # ── Simulation laufen lassen ───────────────────────────────────────────
        deadline = time.time() + self.step_dur
        while time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.05)

        # ── Frische Zustände lesen ────────────────────────────────────────────
        obs = self._get_obs()

        fx, fy, fz = self._node.follower_x, self._node.follower_y, self._node.follower_z
        lx, ly, _lz, _lyaw = self._node.get_leader_pose()

        pred_x, pred_y, pred_z, pred_yaw, data_age, lsurge, lyaw_rate = self._dead_reckoning()

        ideal_x = pred_x + 0.0
        ideal_y = pred_y + self.lateral_offset_y
        ideal_z = pred_z

        form_err    = math.sqrt((fx-ideal_x)**2 + (fy-ideal_y)**2 + (fz-ideal_z)**2)
        actual_dist = math.sqrt((fx-lx)**2 + (fy-ly)**2)
        dist_goal   = math.sqrt((self.goal_x-fx)**2 + (self.goal_y-fy)**2)
        sonar_min   = self._get_min_sonar()

        # ── Reward ────────────────────────────────────────────────────────────
        r_formation = -form_err * 2.0
        r_progress  = ((self._prev_dist_goal - dist_goal) * 1.5
                       if self._prev_dist_goal is not None else 0.0)
        r_depth     = -abs(fz - pred_z) * 1.0
        r_time      = -0.05
        r_tight     =  1.0 if form_err < 0.5 else 0.0
        r_collision = -20.0 if sonar_min < 0.8 else 0.0

        reward = r_formation + r_progress + r_depth + r_time + r_tight + r_collision

        self._prev_dist_goal = dist_goal

        # ── Terminierungsbedingungen ───────────────────────────────────────────
        terminated = False
        truncated  = False

        if sonar_min < 0.3:
            # Kollision: zu nah an Hindernis
            reward    += -50.0
            terminated = True

        elif dist_goal < 2.0 and form_err < 2.5:
            # Erfolg: Ziel erreicht UND Formation gehalten
            reward    += 100.0
            terminated = True

        elif self._step_count >= self.max_steps:
            # Timeout
            reward   += -10.0
            truncated = True

        if terminated or truncated:
            self._node.send_follower_cmd_vel(0.0, 0.0, 0.0)
            status = ("ERFOLG" if (dist_goal < 2.0 and form_err < 2.5)
                      else ("KOLLISION" if sonar_min < 0.3 else "TIMEOUT"))
            print(f"  [Ep{self._episode:4d}|Schritt{self._step_count:4d}] "
                  f"{status}  dist_goal={dist_goal:.1f}m  "
                  f"form_err={form_err:.2f}m  reward={reward:.1f}")

        info = {
            "step":        self._step_count,
            "dist_goal":   dist_goal,
            "form_err":    form_err,
            "actual_dist": actual_dist,
            "data_age":    data_age,
            "sonar_min":   sonar_min,
            "fx": fx, "fy": fy, "fz": fz,
            "lx": lx, "ly": ly,
        }

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Ressourcen freigeben — Leader-Thread und ROS2-Node stoppen."""
        self._stop_leader_controller()
        try:
            self._node.send_all_stop()
            self._executor.shutdown(wait=False)
            self._node.destroy_node()
        except Exception:
            pass

    def render(self) -> None:
        """Rendering übernimmt Gazebo."""
        pass

    # ══════════════════════════════════════════════════════════════════════════
    # Observation
    # ══════════════════════════════════════════════════════════════════════════

    def _get_obs(self) -> np.ndarray:
        """
        Baut den 30-dimensionalen Beobachtungsvektor zusammen.
        Alle Werte werden auf [-1, 1] normiert und geclampt.
        """
        self._executor.spin_once(timeout_sec=0.05)

        fx   = self._node.follower_x
        fy   = self._node.follower_y
        fz   = self._node.follower_z
        fyaw = self._node.follower_yaw

        lx, ly, _lz, _lyaw = self._node.get_leader_pose()

        pred_x, pred_y, pred_z, pred_yaw, data_age, lsurge, lyaw_rate = self._dead_reckoning()

        # Formationsfehler zum Ideal-Slot
        ideal_y    = pred_y + self.lateral_offset_y
        form_err_x = pred_x  - fx
        form_err_y = ideal_y - fy
        form_err_z = pred_z  - fz
        form_err_3d = math.sqrt(form_err_x**2 + form_err_y**2 + form_err_z**2)

        dist_goal   = math.sqrt((self.goal_x-fx)**2 + (self.goal_y-fy)**2)
        actual_dist = math.sqrt((fx-lx)**2 + (fy-ly)**2)

        sonar = self._get_sonar_bins()

        obs = np.array([
            fx  / 100.0,                                            # [0]
            fy  / 100.0,                                            # [1]
            fz  / 100.0,                                            # [2]
            math.sin(fyaw),                                         # [3]
            math.cos(fyaw),                                         # [4]
            (self.goal_x - fx) / 100.0,                            # [5] x-Abstand zum Ziel
            (self.goal_y - fy) / 100.0,                            # [6] y-Abstand zum Ziel
            dist_goal / 100.0,                                      # [7]
            form_err_x / 10.0,                                      # [8]
            form_err_y / 10.0,                                      # [9]
            form_err_z / 10.0,                                      # [10]
            form_err_3d / 10.0,                                     # [11]
            pred_x / 100.0,                                         # [12]
            pred_y / 100.0,                                         # [13]
            pred_z / 100.0,                                         # [14]
            math.sin(pred_yaw),                                     # [15]
            math.cos(pred_yaw),                                     # [16]
            min(data_age / 5.0, 1.0),                              # [17] normierte Datenverzögerung
            float(np.clip(lsurge   / 0.5, -1.0, 1.0)),            # [18]
            float(np.clip(lyaw_rate / 0.5, -1.0, 1.0)),           # [19]
            *sonar,                                                 # [20-27] Follower-Sonar
            actual_dist / 10.0,                                     # [28]
            float(np.clip((actual_dist - self.lateral_offset_y)
                          / self.lateral_offset_y, -1.0, 1.0)),   # [29]
        ], dtype=np.float32)

        return np.clip(obs, -1.0, 1.0)

    # ══════════════════════════════════════════════════════════════════════════
    # Dead Reckoning — Leader-Position aus akustischem Paket schätzen
    # ══════════════════════════════════════════════════════════════════════════

    def _dead_reckoning(self) -> tuple[float, float, float, float, float, float, float]:
        """
        Schätzt die aktuelle Leader-Position aus dem letzten Akustikpaket.

        Rückgabe: (pred_x, pred_y, pred_z, pred_yaw, data_age, lsurge, lyaw_rate)
        Falls kein Paket: Fallback auf Follower-Position minus Offset.
        """
        packet = self._modem.receive()

        if packet is None:
            # Kein Akustikpaket empfangen — konservatives Fallback
            fx = self._node.follower_x
            fy = self._node.follower_y
            return fx, fy - self.lateral_offset_y, self.goal_z, 0.0, 5.0, 0.0, 0.0

        lx       = float(packet["x"])
        ly       = float(packet["y"])
        lz       = float(packet["z"])
        lyaw     = float(packet["yaw"])
        lsurge   = float(packet["surge"])
        lyaw_rate = float(packet["yaw_rate"])
        recv_t   = float(packet["receive_time"])

        dt = time.time() - recv_t

        # Kinematische Fortschreibung
        pred_x   = lx + lsurge * math.cos(lyaw) * dt
        pred_y   = ly + lsurge * math.sin(lyaw) * dt
        pred_z   = lz          # Tiefenregler hält Tiefe stabil
        pred_yaw = _wrap_angle(lyaw + lyaw_rate * dt)

        return pred_x, pred_y, pred_z, pred_yaw, dt, lsurge, lyaw_rate

    # ══════════════════════════════════════════════════════════════════════════
    # Sonar-Hilfsmethoden
    # ══════════════════════════════════════════════════════════════════════════

    def _get_sonar_bins(self, n_bins: int = 8, sonar_max: float = 15.0) -> np.ndarray:
        """Teilt Follower-Sonar in n_bins gleichmäßige 45°-Sektoren auf."""
        bins = np.ones(n_bins, dtype=np.float32)
        ranges = self._node.follower_sonar_ranges
        if not self._node.follower_have_sonar or not ranges:
            return bins
        n = len(ranges)
        bin_size = n // n_bins
        if bin_size == 0:
            return bins
        for b in range(n_bins):
            s = b * bin_size
            e = s + bin_size
            sektor = [r for r in ranges[s:e]
                      if not math.isnan(r) and not math.isinf(r) and r > 0]
            if sektor:
                bins[b] = min(sektor) / sonar_max
        return np.clip(bins, 0.0, 1.0)

    def _get_min_sonar(self, min_valid: float = 0.60) -> float:
        """
        Gibt die minimale gültige Sonar-Distanz zurück.
        Werte <= min_valid (Nahbereichsartefakte) werden ignoriert.
        """
        ranges = self._node.follower_sonar_ranges
        if not self._node.follower_have_sonar or not ranges:
            return float("inf")
        gueltige = [
            r for r in ranges
            if not math.isnan(r) and not math.isinf(r)
            and r > min_valid and r <= 15.0
        ]
        return min(gueltige) if gueltige else float("inf")

    # ══════════════════════════════════════════════════════════════════════════
    # Leader-Controller (Background-Thread, 10 Hz, P-Regler)
    # ══════════════════════════════════════════════════════════════════════════

    def _start_leader_controller(self) -> None:
        """Startet den Leader-Controller-Thread."""
        self._leader_running = True
        self._leader_thread  = threading.Thread(
            target    = self._leader_controller_loop,
            daemon    = True,
            name      = "leader_ctrl",
        )
        self._leader_thread.start()

    def _stop_leader_controller(self) -> None:
        """Stoppt den Leader-Controller-Thread (wartet max. 2 s)."""
        self._leader_running = False
        if self._leader_thread is not None and self._leader_thread.is_alive():
            self._leader_thread.join(timeout=2.0)
        self._leader_thread = None

    def _leader_controller_loop(self) -> None:
        """
        Läuft im Background-Thread mit ~10 Hz.
        P-Regler navigiert den Leader von (0,0,-90) nach (goal_x, goal_y, -90).
        Sendet jede Iteration ein Akustikpaket mit aktuellem Zustand.
        """
        while self._leader_running:
            lx, ly, lz, lyaw = self._node.get_leader_pose()

            dx   = self.goal_x - lx
            dy   = self.goal_y - ly
            dist = math.sqrt(dx * dx + dy * dy)

            if dist > 1.5:
                desired_yaw = math.atan2(dy, dx)
                yaw_err     = _wrap_angle(desired_yaw - lyaw)
                surge       = float(np.clip(0.25 * dist, 0.05, 0.35))
                yaw_cmd     = float(np.clip(1.2 * yaw_err, -0.45, 0.45))
            else:
                # Ziel erreicht — halten
                surge   = 0.0
                yaw_cmd = 0.0

            self._node.send_leader_cmd_vel(surge, yaw_cmd, 0.0)

            # Akustikpaket senden (rate-limited, mit möglichem Verlust)
            self._modem.send({
                "x":        lx,
                "y":        ly,
                "z":        lz,
                "yaw":      lyaw,
                "surge":    surge,
                "yaw_rate": yaw_cmd,
            })

            time.sleep(0.1)   # 10 Hz

    # ══════════════════════════════════════════════════════════════════════════
    # Hilfsmethoden
    # ══════════════════════════════════════════════════════════════════════════

    def _spin_until_both_odom(self, timeout: float = 6.0) -> None:
        """Wartet bis Odometry von BEIDEN AUVs eingetroffen ist."""
        self._node.leader_have_odom   = False
        self._node.follower_have_odom = False
        deadline = time.time() + timeout
        while time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.1)
            if self._node.leader_have_odom and self._node.follower_have_odom:
                return
        missing = []
        if not self._node.leader_have_odom:   missing.append("Leader")
        if not self._node.follower_have_odom: missing.append("Follower")
        print(f"[FormationEnv] WARNUNG: Odom-Timeout für {missing} — "
              "läuft spawn_formation.launch.py?")
