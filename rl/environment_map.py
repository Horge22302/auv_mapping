#!/usr/bin/env python3
"""
environment.py — Gymnasium-kompatible BlueROV2 AUV-Umgebung (ROS2 / Gazebo)
=============================================================================
Basiert auf auv_gym_env.py (getestet, funktionierend).
Erweiterung: optionale modulare BelohnungsFunktion aus reward.py.

Observation (Box, 26 floats, alle in [-1, 1]):
    [0-1]   x/max_dist, y/max_dist     — Position XY (normiert)
    [2]     z/100.0                    — Tiefe (normiert auf 100 m)
    [3-4]   sin(yaw), cos(yaw)         — Orientierung (kein Winkelsprung)
    [5-7]   dx,dy,dz / max_dist        — Zielvektor (normiert)
    [8]     dist_xy / max_dist         — Horizontale Distanz (normiert)
    [9]     dist_3d / max_dist         — 3D-Distanz (normiert)
    [10-17] sonar_bins[8]              — Mindestdistanz je 45°-Sektor / sonar_max
    [18-25] map_features[8]             — lokale OccupancyGrid-Features aus /map

Action (Box, 3 floats, [-1, +1]):
    [0] surge  — Vorwärts/Rückwärts (× max_surge m/s)
    [1] yaw    — Drehung links/rechts (× max_yaw rad/s)
    [2] heave  — Auf/Ab (× max_heave m/s)

Topics (Gazebo muss laufen + ROS2-Bridge aktiv sein):
    Sub: /model/bluerov2_heavy/odometry        (nav_msgs/Odometry)
    Sub: /model/bluerov2_heavy/scanning_sonar  (sensor_msgs/LaserScan)
    Sub: /map                                  (nav_msgs/OccupancyGrid)
    Pub: /model/bluerov2_heavy/cmd_vel         (geometry_msgs/Twist)

reset() teleportiert via: gz service -s /world/oceans_waves/set_pose
"""

import math
import time
import subprocess
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64

# Modulare Belohnungsfunktion aus reward.py (optional — Fallback-Reward integriert)
try:
    from reward import BelohnungsFunktion, RewardKontext
    _REWARD_MODULE_OK = True
except ImportError:
    _REWARD_MODULE_OK = False


# ══════════════════════════════════════════════════════════════════════════════
# Hilfsfunktionen
# ══════════════════════════════════════════════════════════════════════════════

def _yaw_from_quat(q) -> float:
    """Extrahiert den Yaw-Winkel aus einem ROS2-Quaternion."""
    siny = 2 * (q.w * q.z + q.x * q.y)
    cosy = 1 - 2 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _set_gz_pose(model_name: str, x: float, y: float, z: float,
                 world: str = "oceans_waves") -> None:
    """
    Teleportiert ein Gazebo-Modell via gz service.
    Blockiert max. 3 s — Fehler werden still ignoriert.
    """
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
# Interner ROS2-Node
# ══════════════════════════════════════════════════════════════════════════════

class _AUVNode(Node):
    """
    Interner ROS2-Node — sammelt Sensordaten, sendet Befehle.
    Wird ausschließlich von AUVEnv verwaltet.
    """

    def __init__(self):
        super().__init__("auv_gym_node")

        # ── Zustand ────────────────────────────────────────────────────────────
        self.x = self.y = self.z = 0.0
        self.yaw       = 0.0
        self.have_odom = False
        self.sonar_ranges = []
        self.have_sonar   = False

        self.map_msg      = None
        self.have_map     = False

        # ── Publisher ──────────────────────────────────────────────────────────
        # cmd_vel → cmd_vel_to_bluerov_thrusters-Node verarbeitet den Befehl weiter
        self.cmd_pub = self.create_publisher(
            Twist, "/model/bluerov2_heavy/cmd_vel", 1)

        # Direkter Thruster-Zugriff (Fallback falls Thruster-Controller nicht läuft)
        self.thr_pubs = []
        for i in range(1, 9):
            self.thr_pubs.append(self.create_publisher(
                Float64,
                f"/model/bluerov2_heavy/joint/thruster{i}_joint/cmd_thrust",
                1))

        # ── Subscriber ────────────────────────────────────────────────────────
        self.create_subscription(
            Odometry,
            "/model/bluerov2_heavy/odometry",
            self._odom_cb, 1)
        self.create_subscription(
            LaserScan,
            "/model/bluerov2_heavy/scanning_sonar",
            self._sonar_cb, 1)

        self.create_subscription(
            OccupancyGrid,
            "/map",
            self._map_cb, 1)

    def _odom_cb(self, msg: Odometry) -> None:
        """Speichert aktuelle Position und Orientierung aus Odometry."""
        self.x   = msg.pose.pose.position.x
        self.y   = msg.pose.pose.position.y
        self.z   = msg.pose.pose.position.z
        self.yaw = _yaw_from_quat(msg.pose.pose.orientation)
        self.have_odom = True

    def _sonar_cb(self, msg: LaserScan) -> None:
        """Speichert rohe Sonar-Ranges."""
        self.sonar_ranges = list(msg.ranges)
        self.have_sonar   = True

    def _map_cb(self, msg: OccupancyGrid) -> None:
        """Speichert die aktuelle OccupancyGrid-Karte."""
        self.map_msg = msg
        self.have_map = True

    def send_cmd_vel(self, surge: float, yaw_rate: float, heave: float) -> None:
        """Sendet Geschwindigkeitsbefehl an das AUV."""
        cmd = Twist()
        cmd.linear.x  = float(surge)
        cmd.linear.z  = float(heave)
        cmd.angular.z = float(yaw_rate)
        self.cmd_pub.publish(cmd)

    def send_stop(self) -> None:
        """Stoppt das AUV (alle Befehle = 0)."""
        self.send_cmd_vel(0.0, 0.0, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# Gymnasium Environment
# ══════════════════════════════════════════════════════════════════════════════

class AUVEnv(gym.Env):
    """
    Gymnasium-kompatible Umgebung für BlueROV2 Navigation in Gazebo Harmonic.

    Gazebo + ROS2-Bridges müssen vor dem Instanziieren laufen.
    Diese Klasse verbindet sich nur mit bestehenden Topics.

    Verwendung:
        env = AUVEnv()                          # Inline-Reward (Fallback)
        env = AUVEnv(belohnungs_funktion=bf)   # Modularer Reward aus reward.py
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        # ── Ziel ─────────────────────────────────────────────────────────────
        goal_x:         float = 20.0,
        goal_y:         float = 0.0,
        goal_z:         float = -90.0,
        goal_tolerance: float = 2.0,        # m — Episode erfolgreich wenn dist < tol

        # ── Start ─────────────────────────────────────────────────────────────
        start_x:         float = 0.0,
        start_y:         float = 0.0,
        start_z:         float = -90.0,
        randomize_start: bool  = False,     # Startpunkt ±5 m zufällig variieren
        randomize_goal:  bool  = False,     # Ziel zufällig ±50 m wählen

        # ── Episode ───────────────────────────────────────────────────────────
        max_steps:     int   = 300,
        step_duration: float = 0.5,         # s — wie lange eine Aktion gilt

        # ── Observation ───────────────────────────────────────────────────────
        sonar_bins:      int   = 8,         # Anzahl 45°-Sonar-Sektoren
        sonar_max_range: float = 15.0,      # m — Normierungsmaßstab Sonar
        max_dist:        float = 100.0,     # m — Normierungsmaßstab Position
        map_feature_range: float = 12.0,    # m — lokaler Kartenausschnitt für Features

        # ── Aktionsskalierung ─────────────────────────────────────────────────
        max_surge: float = 0.5,             # m/s
        max_yaw:   float = 0.5,             # rad/s
        max_heave: float = 0.2,             # m/s

        # ── Inline-Reward-Parameter (Fallback wenn kein belohnungs_funktion) ──
        reward_goal:       float = 100.0,
        reward_collision:  float = -50.0,
        reward_timeout:    float = -10.0,
        reward_step:       float = -0.1,
        reward_dist_scale: float = 2.0,

        # ── Kollisionserkennung ───────────────────────────────────────────────
        collision_dist: float = 0.5,        # m — Sonar < dieser Wert → Kollision

        # ── Gazebo ────────────────────────────────────────────────────────────
        gz_world:    str  = "oceans_waves",
        gz_model:    str  = "bluerov2_heavy",
        use_set_pose: bool = True,          # False = kein Teleport in reset()

        # ── Modulare Belohnungsfunktion (bevorzugt gegenüber Inline-Reward) ───
        belohnungs_funktion: Optional["BelohnungsFunktion"] = None,

        # ── Gymnasium ─────────────────────────────────────────────────────────
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        # ── Konfiguration speichern ────────────────────────────────────────────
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
        self.map_feature_range = map_feature_range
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
        self.belohnungs_funktion = belohnungs_funktion
        self.render_mode     = render_mode

        # ── Gymnasium Spaces ──────────────────────────────────────────────────
        self.map_feature_count = 8
        obs_dim = 10 + sonar_bins + self.map_feature_count   # 10 skalare + 8 Sonar-Bins + 8 Map-Features = 26

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # ── Episodenzustand ────────────────────────────────────────────────────
        self._step_count   = 0
        self._prev_dist    = None   # Distanz aus dem letzten Schritt für DistanzReward
        self._episode      = 0
        self._total_reward = 0.0
        self._current_goal = (goal_x, goal_y, goal_z)  # gültig vor erstem reset()

        # ── ROS2-Node aufbauen ─────────────────────────────────────────────────
        if not rclpy.ok():
            rclpy.init()
        self._node     = _AUVNode()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)

        print(f"[AUVEnv] initialisiert")
        print(f"  Ziel:    ({goal_x}, {goal_y}, {goal_z})  tol={goal_tolerance}m")
        print(f"  Start:   ({start_x}, {start_y}, {start_z})")
        print(f"  obs={obs_dim}  act=3  max_steps={max_steps}  step_dur={step_duration}s")
        print(f"  Map-Features: /map aktiv, range={map_feature_range}m")
        if belohnungs_funktion:
            print(f"  {belohnungs_funktion}")
        else:
            print(f"  Reward: Inline-Fallback (goal={reward_goal}, "
                  f"coll={reward_collision}, dist_scale={reward_dist_scale})")

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        """
        Setzt die Episode zurück.
        1. AUV stoppen  2. (optional) teleportieren  3. auf Odometry warten
        """
        super().reset(seed=seed)

        self._episode      += 1
        self._step_count    = 0
        self._prev_dist     = None
        self._total_reward  = 0.0

        # Startposition (optional zufällig)
        sx = self.start_x
        sy = self.start_y
        sz = self.start_z
        if self.rand_start and seed is not None:
            rng = np.random.default_rng(seed)
            sx += rng.uniform(-5.0, 5.0)
            sy += rng.uniform(-5.0, 5.0)

        # Zielposition (optional zufällig)
        gx = self.goal_x
        gy = self.goal_y
        if self.rand_goal and seed is not None:
            rng = np.random.default_rng(seed + 1)
            gx = rng.uniform(-50.0, 50.0)
            gy = rng.uniform(-50.0, 50.0)
        self._current_goal = (gx, gy, self.goal_z)

        # AUV anhalten, dann teleportieren
        self._node.send_stop()
        if self.use_set_pose:
            _set_gz_pose(self.gz_model, sx, sy, sz, self.gz_world)
            time.sleep(0.5)   # Gazebo braucht kurz um die Pose zu übernehmen

        # Auf erste Odometry warten
        self._spin_until_odom(timeout=5.0)

        obs  = self._get_obs()
        info = {"episode": self._episode, "goal": self._current_goal}
        return obs, info

    def step(self, action):
        """
        Führt eine Aktion für step_dur Sekunden aus.
        Berechnet Reward entweder über modulare BelohnungsFunktion
        oder über den integrierten Fallback-Reward.
        """
        self._step_count += 1

        # ── Aktion skalieren und senden ────────────────────────────────────────
        surge = float(action[0]) * self.max_surge
        yaw   = float(action[1]) * self.max_yaw
        heave = float(action[2]) * self.max_heave
        self._node.send_cmd_vel(surge, yaw, heave)

        # ── Simulation laufen lassen (spin_once-Schleife statt sleep+single) ──
        deadline = time.time() + self.step_dur
        while time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.05)

        # ── Observation und Distanz berechnen ──────────────────────────────────
        obs = self._get_obs()

        gx, gy, gz = self._current_goal
        dx      = gx - self._node.x
        dy      = gy - self._node.y
        dz      = gz - self._node.z
        dist_xy = math.sqrt(dx * dx + dy * dy)
        dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        # ── Terminierungsbedingungen ───────────────────────────────────────────
        ziel_erreicht = dist_xy < self.goal_tol
        kollision     = self._check_collision()
        timeout       = (self._step_count >= self.max_steps
                         and not ziel_erreicht and not kollision)

        terminated = ziel_erreicht or kollision
        truncated  = timeout

        # ── Reward berechnen (modulare Funktion bevorzugt) ────────────────────
        if self.belohnungs_funktion is not None and _REWARD_MODULE_OK:
            kontext = RewardKontext(
                dist_xy      = dist_xy,
                prev_dist_xy = self._prev_dist,
                ziel_erreicht = ziel_erreicht,
                kollision     = kollision,
                timeout       = timeout,
                schritt_nr    = self._step_count,
            )
            reward, _ = self.belohnungs_funktion.berechnen(kontext)
        else:
            # Inline-Fallback: exakt wie in AUVGymEnv aus auv_gym_env.py
            reward = self.rew_step
            if self._prev_dist is not None:
                reward += (self._prev_dist - dist_xy) * self.rew_dist_scale
            if ziel_erreicht:
                reward += self.rew_goal
            elif kollision:
                reward += self.rew_coll
            elif timeout:
                reward += self.rew_timeout

        self._prev_dist     = dist_xy
        self._total_reward += reward

        if terminated or truncated:
            self._node.send_stop()
            status = "ZIEL" if ziel_erreicht else ("KOLLISION" if kollision else "TIMEOUT")
            print(f"  [Ep{self._episode:4d}|Schritt{self._step_count:4d}] "
                  f"{status}  dist={dist_xy:.2f}m  gesamt={self._total_reward:.1f}")

        info = {
            "step":          self._step_count,
            "dist_xy":       dist_xy,
            "dist_3d":       dist_3d,
            "x":             self._node.x,
            "y":             self._node.y,
            "z":             self._node.z,
            "ziel_erreicht": ziel_erreicht,
            "kollision":     kollision,
            "reward":        reward,
        }

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Gibt ROS2-Ressourcen frei."""
        try:
            self._node.send_stop()
            self._executor.shutdown(wait=False)
            self._node.destroy_node()
        except Exception:
            pass

    def render(self) -> None:
        """Rendering übernimmt Gazebo — hier nichts zu tun."""
        pass

    # ── Observation ───────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """
        Baut den 26-dimensionalen Beobachtungsvektor zusammen.
        Alle Werte werden auf [-1, 1] normiert und geclampt.
        """
        self._executor.spin_once(timeout_sec=0.05)

        gx, gy, gz = self._current_goal
        x   = self._node.x
        y   = self._node.y
        z   = self._node.z
        yaw = self._node.yaw

        dx = (gx - x) / self.max_dist
        dy = (gy - y) / self.max_dist
        dz = (gz - z) / self.max_dist

        dist_xy = math.sqrt((gx - x) ** 2 + (gy - y) ** 2)            / self.max_dist
        dist_3d = math.sqrt((gx - x) ** 2 + (gy - y) ** 2 + (gz - z) ** 2) / self.max_dist

        sonar = self._get_sonar_bins()
        map_features = self._get_map_features(x, y, yaw, gx, gy)

        obs = np.array([
            x / self.max_dist,   # [0] Position X
            y / self.max_dist,   # [1] Position Y
            z / 100.0,           # [2] Tiefe (normiert auf 100 m)
            math.sin(yaw),       # [3] sin(ψ) — kein Winkelsprung
            math.cos(yaw),       # [4] cos(ψ)
            dx, dy, dz,          # [5-7] Zielvektor (normiert)
            dist_xy,             # [8] Horizontale Distanz (normiert)
            dist_3d,             # [9] 3D-Distanz (normiert)
            *sonar,              # [10-17] Sonar-Bins
            *map_features,       # [18-25] lokale Map-Features aus /map
        ], dtype=np.float32)

        return np.clip(obs, -1.0, 1.0)

    def _get_sonar_bins(self) -> np.ndarray:
        """
        Teilt Sonar-Ranges in sonar_bins gleichmäßige 45°-Sektoren auf.
        Jeder Bin = min-Distanz im Sektor / sonar_max, normiert auf [0, 1].
        Default 1.0 = kein Hindernis erkannt.
        """
        bins = np.ones(self.sonar_bins, dtype=np.float32)

        if not self._node.have_sonar or not self._node.sonar_ranges:
            return bins

        ranges   = self._node.sonar_ranges
        n        = len(ranges)
        bin_size = n // self.sonar_bins
        if bin_size == 0:
            return bins

        for b in range(self.sonar_bins):
            start  = b * bin_size
            end    = start + bin_size
            sektor = [r for r in ranges[start:end]
                      if not math.isnan(r) and not math.isinf(r) and r > 0]
            if sektor:
                bins[b] = min(sektor) / self.sonar_max

        return np.clip(bins, 0.0, 1.0)


    def _get_map_features(self, x: float, y: float, yaw: float, gx: float, gy: float) -> np.ndarray:
        """
        Extrahiert kompakte lokale Kartenfeatures aus /map.

        Rückgabe 8 Werte in [0, 1]:
            [0] free_front       Anteil freier Zellen vor dem AUV
            [1] unknown_front    Anteil unbekannter Zellen vor dem AUV
            [2] occupied_front   Anteil belegter Zellen vor dem AUV
            [3] free_left        Anteil freier Zellen links
            [4] occupied_left    Anteil belegter Zellen links
            [5] free_right       Anteil freier Zellen rechts
            [6] occupied_right   Anteil belegter Zellen rechts
            [7] clear_to_goal    direkte Linie Richtung Ziel frei, 0.5 bei unbekannt, 0 bei Hindernis

        Damit bekommt der Agent nicht die ganze Karte als Bild, sondern eine robuste,
        kompakte Zustandsbeschreibung. Das passt besser zu realistischen AUV-Systemen
        und späterer akustischer Kommunikation.
        """
        default = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], dtype=np.float32)

        if not self._node.have_map or self._node.map_msg is None:
            return default

        msg = self._node.map_msg
        info = msg.info
        width = int(info.width)
        height = int(info.height)
        res = float(info.resolution)

        if width <= 0 or height <= 0 or res <= 0:
            return default

        data = np.asarray(msg.data, dtype=np.int16).reshape((height, width))

        ox = float(info.origin.position.x)
        oy = float(info.origin.position.y)

        def world_to_cell(wx: float, wy: float):
            mx = int((wx - ox) / res)
            my = int((wy - oy) / res)
            if mx < 0 or my < 0 or mx >= width or my >= height:
                return None
            return mx, my

        center = world_to_cell(x, y)
        if center is None:
            return default

        cx, cy = center
        radius_cells = max(1, int(self.map_feature_range / res))

        front_vals = []
        left_vals = []
        right_vals = []

        for iy in range(max(0, cy - radius_cells), min(height, cy + radius_cells + 1)):
            for ix in range(max(0, cx - radius_cells), min(width, cx + radius_cells + 1)):
                wx = ox + (ix + 0.5) * res
                wy = oy + (iy + 0.5) * res

                vx = wx - x
                vy = wy - y
                dist = math.hypot(vx, vy)
                if dist < 0.5 or dist > self.map_feature_range:
                    continue

                rel = math.atan2(math.sin(math.atan2(vy, vx) - yaw),
                                 math.cos(math.atan2(vy, vx) - yaw))

                val = int(data[iy, ix])

                # Frontsektor ±35°
                if abs(rel) <= math.radians(35.0):
                    front_vals.append(val)

                # Linker Seitenbereich
                elif math.radians(45.0) <= rel <= math.radians(135.0):
                    left_vals.append(val)

                # Rechter Seitenbereich
                elif -math.radians(135.0) <= rel <= -math.radians(45.0):
                    right_vals.append(val)

        def ratios(vals):
            if not vals:
                return 0.0, 1.0, 0.0
            vals = np.asarray(vals)
            n = float(len(vals))
            unknown = float(np.sum(vals < 0)) / n
            occupied = float(np.sum(vals >= 50)) / n
            free = float(np.sum((vals >= 0) & (vals < 50))) / n
            return free, unknown, occupied

        free_f, unk_f, occ_f = ratios(front_vals)
        free_l, _, occ_l = ratios(left_vals)
        free_r, _, occ_r = ratios(right_vals)

        clear_to_goal = self._line_to_goal_feature(x, y, gx, gy, data, ox, oy, res, width, height)

        return np.clip(np.array([
            free_f,
            unk_f,
            occ_f,
            free_l,
            occ_l,
            free_r,
            occ_r,
            clear_to_goal,
        ], dtype=np.float32), 0.0, 1.0)

    def _line_to_goal_feature(
        self,
        x: float,
        y: float,
        gx: float,
        gy: float,
        data: np.ndarray,
        ox: float,
        oy: float,
        res: float,
        width: int,
        height: int,
    ) -> float:
        """
        Prüft die direkte Linie vom AUV in Richtung Ziel bis maximal map_feature_range.

        Rückgabe:
            1.0 = Linie ist auf bekannter Karte frei
            0.5 = Linie enthält unbekannte Zellen, aber kein Hindernis
            0.0 = Linie enthält belegte Zellen
        """
        dx = gx - x
        dy = gy - y
        dist = math.hypot(dx, dy)

        if dist < 1e-6:
            return 1.0

        check_dist = min(dist, self.map_feature_range)
        steps = max(2, int(check_dist / max(res, 1e-6)))

        saw_unknown = False

        for i in range(1, steps + 1):
            a = i / steps
            wx = x + (dx / dist) * check_dist * a
            wy = y + (dy / dist) * check_dist * a

            mx = int((wx - ox) / res)
            my = int((wy - oy) / res)

            if mx < 0 or my < 0 or mx >= width or my >= height:
                saw_unknown = True
                continue

            val = int(data[my, mx])
            if val >= 50:
                return 0.0
            if val < 0:
                saw_unknown = True

        return 0.5 if saw_unknown else 1.0


    def _check_collision(self) -> bool:
        """
        Kollisionserkennung über Sonar.

        Wichtig:
        Der mechanische Sonar liefert im Nahbereich oft Werte direkt am range_min
        ca. 0.30 m. Diese Werte sind hier keine echte Kollision, sondern sehr
        wahrscheinlich Self-Hits, Boden-/Modellartefakte oder ungültige Nahbereichs-
        Rückgaben. Deshalb werden Werte <= 0.60 m ignoriert.

        Eine Kollision wird nur erkannt, wenn ein gültiger Sonarwert zwischen
        min_valid_collision_range und collision_dist liegt.
        """
        if not self._node.have_sonar or not self._node.sonar_ranges:
            return False

        min_valid_collision_range = 0.60

        gueltige = []
        for r in self._node.sonar_ranges:
            try:
                rf = float(r)
            except Exception:
                continue

            if not np.isfinite(rf):
                continue

            if rf <= min_valid_collision_range:
                continue

            if rf <= self.sonar_max:
                gueltige.append(rf)

        if not gueltige:
            return False

        min_dist = min(gueltige)
        return min_dist < self.col_dist

    def _spin_until_odom(self, timeout: float = 5.0) -> None:
        """Wartet bis Odometry eingetroffen ist (max. timeout Sekunden)."""
        self._node.have_odom = False
        deadline = time.time() + timeout
        while not self._node.have_odom and time.time() < deadline:
            self._executor.spin_once(timeout_sec=0.1)
        if not self._node.have_odom:
            print("[AUVEnv] WARNUNG: Timeout — läuft Gazebo + ROS2-Bridge?")


# Alias für Rückwärtskompatibilität mit auv_gym_env.py
AUVGymEnv = AUVEnv
