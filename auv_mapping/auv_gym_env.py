#!/usr/bin/env python3
"""
auv_gym_env.py — Gymnasium Environment für BlueROV2 in Gazebo Harmonic
=======================================================================
Einzelagent: AUV von Startpunkt A nach Zielpunkt B navigieren.

Observation (15 floats):
  [0]  x          — aktuelle Position
  [1]  y
  [2]  z
  [3]  sin(yaw)   — Orientierung als sin/cos (kein Winkelsprung)
  [4]  cos(yaw)
  [5]  dx         — Vektor zum Ziel (normiert auf max_dist)
  [6]  dy
  [7]  dz
  [8]  dist_xy    — horizontale Distanz zum Ziel (normiert)
  [9]  dist_3d    — 3D-Distanz zum Ziel (normiert)
  [10-17] sonar_bins[8] — min-Distanz pro 45°-Sektor (normiert auf max_range)

Action (3 floats, kontinuierlich [-1, +1]):
  [0]  surge  — vorwärts/rückwärts
  [1]  yaw    — drehen links/rechts
  [2]  heave  — auf/ab (optional, kann auch Depth-Hold übernehmen)

Reward:
  - dense: -distanz_delta pro Schritt (motiviert schnelles Fahren)
  + 100.0 bei Ziel erreicht
  - 50.0  bei Kollision (Sonar < collision_dist)
  - 0.1   pro Schritt (time penalty)
  - 10.0  bei Timeout

Episode-Ende:
  - Ziel erreicht (dist_xy < goal_tolerance)
  - Kollision    (sonar_min < collision_dist)
  - Timeout      (max_steps überschritten)

Installation:
  pip install gymnasium stable-baselines3 --break-system-packages

Verwendung:
  from auv_gym_env import AUVGymEnv
  env = AUVGymEnv()
  obs, info = env.reset()
  obs, reward, terminated, truncated, info = env.step(action)
"""

import math
import time
import subprocess
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64


# ══════════════════════════════════════════════════════════════════════════════
# Hilfsfunktionen
# ══════════════════════════════════════════════════════════════════════════════

def _yaw_from_quat(q):
    siny = 2*(q.w*q.z + q.x*q.y)
    cosy = 1 - 2*(q.y*q.y + q.z*q.z)
    return math.atan2(siny, cosy)


def _set_gz_pose(model_name, x, y, z, world="oceans_waves"):
    """Setzt die Gazebo-Pose eines Modells via gz service."""
    req = (
        f'name: "{model_name}" '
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
# Interner ROS2-Node (läuft im Hintergrund)
# ══════════════════════════════════════════════════════════════════════════════

class _AUVNode(Node):
    """Interner ROS2-Node — sammelt Sensordaten, sendet Befehle."""

    def __init__(self):
        super().__init__("auv_gym_node")

        self.x = self.y = self.z = 0.0
        self.yaw = 0.0
        self.have_odom = False

        self.sonar_ranges = []
        self.have_sonar   = False

        # Publishers
        self.cmd_pub = self.create_publisher(
            Twist, "/model/bluerov2_heavy/cmd_vel", 1)

        # Thruster direkt (falls kein cmd_vel_to_bluerov_thrusters läuft)
        self.thr_pubs = []
        for i in range(1, 9):
            self.thr_pubs.append(self.create_publisher(
                Float64,
                f"/model/bluerov2_heavy/joint/thruster{i}_joint/cmd_thrust",
                1))

        # Subscribers
        self.create_subscription(
            Odometry,
            "/model/bluerov2_heavy/odometry",
            self._odom_cb, 1)
        self.create_subscription(
            LaserScan,
            "/model/bluerov2_heavy/scanning_sonar",
            self._sonar_cb, 1)

    def _odom_cb(self, msg):
        self.x   = msg.pose.pose.position.x
        self.y   = msg.pose.pose.position.y
        self.z   = msg.pose.pose.position.z
        self.yaw = _yaw_from_quat(msg.pose.pose.orientation)
        self.have_odom = True

    def _sonar_cb(self, msg):
        self.sonar_ranges = list(msg.ranges)
        self.have_sonar   = True

    def send_cmd_vel(self, surge, yaw_rate, heave):
        cmd = Twist()
        cmd.linear.x  = float(surge)
        cmd.linear.z  = float(heave)
        cmd.angular.z = float(yaw_rate)
        self.cmd_pub.publish(cmd)

    def send_stop(self):
        self.send_cmd_vel(0.0, 0.0, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# Gymnasium Environment
# ══════════════════════════════════════════════════════════════════════════════

class AUVGymEnv(gym.Env):
    """
    Gymnasium Environment für BlueROV2 Navigation in Gazebo Harmonic.

    Konfigurierbar via Konstruktor-Parameter.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        # ── Ziel ────────────────────────────────────────────────────────────
        goal_x: float = 20.0,
        goal_y: float = 0.0,
        goal_z: float = -90.0,
        goal_tolerance: float = 2.0,        # m — Ziel erreicht wenn dist < tol

        # ── Start ───────────────────────────────────────────────────────────
        start_x: float = 0.0,
        start_y: float = 0.0,
        start_z: float = -90.0,
        randomize_start: bool = False,       # zufälliger Start ±5m
        randomize_goal:  bool = False,       # zufälliges Ziel im Bereich

        # ── Episode ─────────────────────────────────────────────────────────
        max_steps: int = 500,
        step_duration: float = 0.5,          # s — wie lange eine Action gilt

        # ── Observation ─────────────────────────────────────────────────────
        sonar_bins: int = 8,                 # Sonar in N Winkelsektoren
        sonar_max_range: float = 15.0,       # m — Normierungsbereich
        max_dist: float = 100.0,             # m — Normierungsbereich Ziel

        # ── Action-Skalierung ───────────────────────────────────────────────
        max_surge: float = 0.5,              # m/s (cmd_vel)
        max_yaw:   float = 0.5,              # rad/s
        max_heave: float = 0.3,              # m/s

        # ── Reward-Parameter ────────────────────────────────────────────────
        reward_goal:       float = 100.0,
        reward_collision:  float = -50.0,
        reward_timeout:    float = -10.0,
        reward_step:       float = -0.1,     # time penalty pro Schritt
        reward_dist_scale: float = 2.0,      # Skalierung des Distanz-Rewards

        # ── Kollision ───────────────────────────────────────────────────────
        collision_dist: float = 0.5,         # m — Sonar-Mindestdistanz

        # ── Gazebo ──────────────────────────────────────────────────────────
        gz_world: str = "oceans_waves",
        gz_model: str = "bluerov2_heavy",
        use_set_pose: bool = True,           # True = teleport, False = manuell

        # ── Gymnasium ───────────────────────────────────────────────────────
        render_mode: str = None,
    ):
        super().__init__()

        # ── Konfiguration speichern ──────────────────────────────────────────
        self.goal_x          = goal_x
        self.goal_y          = goal_y
        self.goal_z          = goal_z
        self.goal_tol        = goal_tolerance
        self.start_x         = start_x
        self.start_y         = start_y
        self.start_z         = start_z
        self.rand_start      = randomize_start
        self.rand_goal       = randomize_goal
        self.max_steps       = max_steps
        self.step_dur        = step_duration
        self.sonar_bins      = sonar_bins
        self.sonar_max       = sonar_max_range
        self.max_dist        = max_dist
        self.max_surge       = max_surge
        self.max_yaw         = max_yaw
        self.max_heave       = max_heave
        self.rew_goal        = reward_goal
        self.rew_coll        = reward_collision
        self.rew_timeout     = reward_timeout
        self.rew_step        = reward_step
        self.rew_dist_scale  = reward_dist_scale
        self.col_dist        = collision_dist
        self.gz_world        = gz_world
        self.gz_model        = gz_model
        self.use_set_pose    = use_set_pose
        self.render_mode     = render_mode

        # ── Gymnasium Spaces ────────────────────────────────────────────────
        obs_dim = 10 + sonar_bins   # x,y,z, sin/cos yaw, dx,dy,dz, dist_xy, dist_3d + sonar

        self.observation_space = spaces.Box(
            low  = -1.0,
            high =  1.0,
            shape = (obs_dim,),
            dtype = np.float32
        )

        # Action: [surge, yaw, heave] alle in [-1, +1]
        self.action_space = spaces.Box(
            low  = -1.0,
            high =  1.0,
            shape = (3,),
            dtype = np.float32
        )

        # ── State ─────────────────────────────────────────────────────────
        self._step_count    = 0
        self._prev_dist     = None
        self._episode       = 0
        self._total_reward  = 0.0
        self._current_goal  = (goal_x, goal_y, goal_z)  # valid before first reset()

        # ── ROS2 ──────────────────────────────────────────────────────────
        if not rclpy.ok():
            rclpy.init()
        self._node     = _AUVNode()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)

        print(f"[AUVGymEnv] initialisiert")
        print(f"  goal:      ({goal_x}, {goal_y}, {goal_z})")
        print(f"  start:     ({start_x}, {start_y}, {start_z})")
        print(f"  max_steps: {max_steps}  step_dur: {step_duration}s")
        print(f"  obs_dim:   {obs_dim}  action_dim: 3")

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._episode    += 1
        self._step_count  = 0
        self._prev_dist   = None
        self._total_reward = 0.0

        # Startposition (optional zufällig)
        sx = self.start_x
        sy = self.start_y
        sz = self.start_z
        if self.rand_start and seed is not None:
            rng = np.random.default_rng(seed)
            sx += rng.uniform(-5.0, 5.0)
            sy += rng.uniform(-5.0, 5.0)

        # Ziel (optional zufällig)
        gx = self.goal_x
        gy = self.goal_y
        if self.rand_goal and seed is not None:
            rng = np.random.default_rng(seed + 1)
            gx = rng.uniform(-50.0, 50.0)
            gy = rng.uniform(-50.0, 50.0)
        self._current_goal = (gx, gy, self.goal_z)

        # AUV zurücksetzen
        self._node.send_stop()
        if self.use_set_pose:
            _set_gz_pose(self.gz_model, sx, sy, sz, self.gz_world)
            time.sleep(0.5)  # warten bis Gazebo die Pose übernommen hat

        # Auf erste Odometry warten
        self._spin_until_odom(timeout=5.0)

        obs  = self._get_obs()
        info = {"episode": self._episode, "goal": self._current_goal}
        return obs, info

    def step(self, action):
        self._step_count += 1

        # Action skalieren und senden
        surge = float(action[0]) * self.max_surge
        yaw   = float(action[1]) * self.max_yaw
        heave = float(action[2]) * self.max_heave

        self._node.send_cmd_vel(surge, yaw, heave)

        # Run the simulation for step_dur seconds while draining the ROS2 queue.
        deadline = time.time() + self.step_dur
        while time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.05)

        # Observation
        obs = self._get_obs()

        # Distanz zum Ziel
        gx, gy, gz = self._current_goal
        dx  = gx - self._node.x
        dy  = gy - self._node.y
        dz  = gz - self._node.z
        dist_xy = math.sqrt(dx*dx + dy*dy)
        dist_3d = math.sqrt(dx*dx + dy*dy + dz*dz)

        # Reward berechnen
        reward = self.rew_step  # time penalty

        # Distanz-Reward (dense): Fortschritt zum Ziel
        if self._prev_dist is not None:
            dist_improvement = self._prev_dist - dist_xy
            reward += dist_improvement * self.rew_dist_scale
        self._prev_dist = dist_xy

        # Terminierungsbedingungen
        terminated = False
        truncated  = False

        # 1. Ziel erreicht
        if dist_xy < self.goal_tol:
            reward     += self.rew_goal
            terminated  = True
            print(f"  [Ep{self._episode} Step{self._step_count}] "
                  f"ZIEL ERREICHT! dist={dist_xy:.2f}m  "
                  f"total_reward={self._total_reward+reward:.1f}")

        # 2. Kollision
        elif self._check_collision():
            reward     += self.rew_coll
            terminated  = True
            print(f"  [Ep{self._episode} Step{self._step_count}] "
                  f"KOLLISION! dist_xy={dist_xy:.2f}m")

        # 3. Timeout
        elif self._step_count >= self.max_steps:
            reward   += self.rew_timeout
            truncated = True
            print(f"  [Ep{self._episode} Step{self._step_count}] "
                  f"TIMEOUT dist={dist_xy:.2f}m  "
                  f"total_reward={self._total_reward+reward:.1f}")

        self._total_reward += reward

        if terminated or truncated:
            self._node.send_stop()

        info = {
            "step":       self._step_count,
            "dist_xy":    dist_xy,
            "dist_3d":    dist_3d,
            "x":          self._node.x,
            "y":          self._node.y,
            "z":          self._node.z,
            "reward":     reward,
        }

        return obs, reward, terminated, truncated, info

    def close(self):
        self._node.send_stop()
        self._executor.shutdown()
        self._node.destroy_node()

    def render(self):
        # Rendering is handled by Gazebo; nothing to do in Python.
        pass

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self):
        self._executor.spin_once(timeout_sec=0.05)

        gx, gy, gz = self._current_goal
        x   = self._node.x
        y   = self._node.y
        z   = self._node.z
        yaw = self._node.yaw

        dx = (gx - x) / self.max_dist
        dy = (gy - y) / self.max_dist
        dz = (gz - z) / self.max_dist

        dist_xy = math.sqrt((gx-x)**2 + (gy-y)**2) / self.max_dist
        dist_3d = math.sqrt((gx-x)**2 + (gy-y)**2 + (gz-z)**2) / self.max_dist

        # Sonar in N Bins aufteilen
        sonar = self._get_sonar_bins()

        obs = np.array([
            x   / self.max_dist,    # Position normiert
            y   / self.max_dist,
            z   / 100.0,            # Tiefe normiert auf 100m
            math.sin(yaw),          # Orientierung
            math.cos(yaw),
            dx, dy, dz,             # Zielvektor normiert
            dist_xy,
            dist_3d,
            *sonar,                 # Sonar-Bins
        ], dtype=np.float32)

        # Clamp auf [-1, 1]
        return np.clip(obs, -1.0, 1.0)

    def _get_sonar_bins(self):
        """Teilt Sonar-Ranges in N Winkelbins auf, gibt min-Distanz zurück."""
        bins = np.ones(self.sonar_bins, dtype=np.float32)  # default: max range

        if not self._node.have_sonar or not self._node.sonar_ranges:
            return bins

        ranges = self._node.sonar_ranges
        n      = len(ranges)
        if n == 0:
            return bins

        bin_size = n // self.sonar_bins
        for b in range(self.sonar_bins):
            start = b * bin_size
            end   = start + bin_size
            sector = [r for r in ranges[start:end]
                      if not math.isnan(r) and not math.isinf(r) and r > 0]
            if sector:
                bins[b] = min(sector) / self.sonar_max

        return np.clip(bins, 0.0, 1.0)

    def _check_collision(self):
        """Kollision wenn Sonar-Mindestdistanz unter Schwellwert."""
        if not self._node.have_sonar or not self._node.sonar_ranges:
            return False
        ranges = [r for r in self._node.sonar_ranges
                  if not math.isnan(r) and not math.isinf(r) and r > 0]
        if not ranges:
            return False
        return min(ranges) < self.col_dist

    # ── Hilfsfunktionen ───────────────────────────────────────────────────────

    def _spin_until_odom(self, timeout=5.0):
        """Wartet bis Odometry verfügbar ist."""
        self._node.have_odom = False
        deadline = time.time() + timeout
        while not self._node.have_odom and time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.1)
        if not self._node.have_odom:
            print("[AUVGymEnv] WARNUNG: Timeout beim Warten auf Odometry")


# ══════════════════════════════════════════════════════════════════════════════
# Trainings-Script (direkt ausführbar)
# ══════════════════════════════════════════════════════════════════════════════

def train():
    """
    Startet PPO-Training mit Stable-Baselines3.
    Voraussetzung: pip install stable-baselines3 --break-system-packages
    """
    try:
        from stable_baselines3 import PPO  # type: ignore
        from stable_baselines3.common.env_checker import check_env  # type: ignore
        from stable_baselines3.common.callbacks import CheckpointCallback  # type: ignore
    except ImportError:
        print("stable-baselines3 nicht installiert!")
        print("pip install stable-baselines3 --break-system-packages")
        return

    print("=" * 55)
    print("  AUV RL Training — PPO")
    print("=" * 55)

    # Environment erstellen
    env = AUVGymEnv(
        goal_x=20.0, goal_y=0.0, goal_z=-90.0,
        goal_tolerance=2.0,
        start_x=0.0,  start_y=0.0, start_z=-90.0,
        max_steps=300,
        step_duration=0.5,
        sonar_bins=8,
        reward_goal=100.0,
        reward_collision=-50.0,
        reward_step=-0.1,
        reward_dist_scale=2.0,
    )

    # Sanity-Check
    print("Prüfe Environment...")
    check_env(env, warn=True)
    print("Environment OK")

    # Checkpoint-Callback: speichert alle 10k Schritte
    checkpoint = CheckpointCallback(
        save_freq=10_000,
        save_path="/root/ros2_auv_ws/models/rl_checkpoints/",
        name_prefix="auv_ppo",
        verbose=1,
    )

    # PPO-Modell
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        tensorboard_log="/root/ros2_auv_ws/logs/auv_ppo/",
    )

    print(f"Starte Training: {model.policy}")
    print("TensorBoard: tensorboard --logdir /root/ros2_auv_ws/logs/auv_ppo/")

    model.learn(
        total_timesteps=200_000,
        callback=checkpoint,
        progress_bar=True,
    )

    model.save("/root/ros2_auv_ws/models/auv_ppo_final")
    print("Modell gespeichert: /root/ros2_auv_ws/models/auv_ppo_final")
    env.close()


if __name__ == "__main__":
    train()
