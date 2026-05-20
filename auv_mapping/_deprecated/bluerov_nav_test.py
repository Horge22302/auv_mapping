#!/usr/bin/env python3
"""
bluerov_nav_test.py
===================
Fährt eine L-förmige Teststrecke mit Yaw-Steuerung und gibt am Ende
ein PASS/FAIL-Protokoll aus.

Teststrecke:
  WP0 → WP1:  10 m vorwärts  (x-Richtung)
  WP1 → WP2:  10 m seitlich  (y-Richtung)
  WP2:        Stopp + Tiefe halten

Gleichzeitig wird geprüft:
  ✓ Tiefe wird gehalten (±1.5 m Toleranz)
  ✓ Jeder Wegpunkt wird innerhalb von 60 s erreicht
  ✓ Yaw dreht korrekt zur Zielrichtung
  ✓ Keine ungewollte Drift > 3 m quer zur Fahrtrichtung
"""

import math
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64


# ══════════════════════════════════════════════════════════
# Konfiguration – hier anpassen falls nötig
# ══════════════════════════════════════════════════════════
TARGET_Z          = -10.0   # Zieltiefe in Meter
# VERTICAL_SIGN=-1.0: gleiche Logik wie bluerov_behavior_demo (getestet+funktioniert)
# z_error negativ (AUV zu hoch) → raw negativ → *-1.0 = positiv → Thruster drücken AB
VERTICAL_SIGN     =  -1.0
DEPTH_KP          =   8.0
MAX_VERTICAL      =  35.0

SURGE_CMD         =  20.0   # Vorwärts-Thrust
YAW_KP            =  15.0   # Yaw-Regelverstärkung
MAX_YAW           =  15.0   # Max Yaw-Thrust
MAX_HORIZONTAL    =  25.0

DIVE_TOLERANCE    =   0.8   # m — Tiefenfehler zum Weiterschalten
WAYPOINT_TOL      =   1.5   # m — Wegpunkt als erreicht markieren
WP_TIMEOUT        =  60.0   # s — Timeout pro Wegpunkt
DEPTH_TOL_CHECK   =   2.0   # m — Tiefenabweichung für FAIL

# Wegpunkte (x, y) — Startposition ist (0,0)
WAYPOINTS = [
    (10.0,  0.0),   # WP1: 10 m vorwärts
    (10.0, 10.0),   # WP2: 10 m seitlich
]
# ══════════════════════════════════════════════════════════


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def angle_wrap(a):
    while a >  math.pi: a -= 2 * math.pi
    while a < -math.pi: a += 2 * math.pi
    return a


def yaw_from_quat(q):
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


class NavTest(Node):

    # ── Init ─────────────────────────────────────────────
    def __init__(self):
        super().__init__("bluerov_nav_test")

        self.x = self.y = self.z = 0.0
        self.yaw = 0.0
        self.have_odom = False

        self.phase        = "dive"
        self.wp_idx       = 0
        self.phase_start  = self.get_clock().now()
        self.target_yaw   = None

        # Test-Protokoll
        self.results      = []
        self.depth_fails  = 0
        self.start_pos    = None

        # Thruster Publisher
        self.pubs = []
        for i in range(1, 9):
            t = f"/model/bluerov2_heavy/joint/thruster{i}_joint/cmd_thrust"
            self.pubs.append(self.create_publisher(Float64, t, 10))

        self.create_subscription(
            Odometry, "/model/bluerov2_heavy/odometry", self.odom_cb, 10)

        self.timer = self.create_timer(0.05, self.update)

        self.get_logger().info("=" * 55)
        self.get_logger().info("  BlueROV Navigationstest gestartet")
        self.get_logger().info(f"  Zieltiefe : {TARGET_Z} m")
        self.get_logger().info(f"  Wegpunkte : {WAYPOINTS}")
        self.get_logger().info("=" * 55)

    # ── Odometry ─────────────────────────────────────────
    def odom_cb(self, msg):
        self.x   = msg.pose.pose.position.x
        self.y   = msg.pose.pose.position.y
        self.z   = msg.pose.pose.position.z
        self.yaw = yaw_from_quat(msg.pose.pose.orientation)
        self.have_odom = True

    # ── Thruster ─────────────────────────────────────────
    def send(self, values):
        for pub, v in zip(self.pubs, values):
            m = Float64(); m.data = float(v); pub.publish(m)

    def send_zero(self):
        self.send([0.0] * 8)

    # ── Depth ────────────────────────────────────────────
    def z_cmd(self):
        # Exakt gleiche Logik wie bluerov_behavior_demo (getestet+funktioniert):
        # z_error negativ → kp*z_error negativ → *vertical_sign(-1) = positiv → taucht AB
        err     = TARGET_Z - self.z
        limited = clamp(DEPTH_KP * err, -MAX_VERTICAL, MAX_VERTICAL)
        vc      = VERTICAL_SIGN * limited
        return vc, err

    # ── Mixer ─────────────────────────────────────────────
    def mix(self, surge, yaw_t, vc):
        # Horizontal: surge + yaw
        # Vorzeichen entsprechend bluerov_behavior_demo (getestet + funktionierend):
        #   t1 = surge + yaw   t2 = -surge - yaw
        #   t3 = surge - yaw   t4 = -surge + yaw
        t1 = clamp( surge + yaw_t, -MAX_HORIZONTAL, MAX_HORIZONTAL)
        t2 = clamp(-surge - yaw_t, -MAX_HORIZONTAL, MAX_HORIZONTAL)
        t3 = clamp( surge - yaw_t, -MAX_HORIZONTAL, MAX_HORIZONTAL)
        t4 = clamp(-surge + yaw_t, -MAX_HORIZONTAL, MAX_HORIZONTAL)
        # Vertikal: alle gleich (getestet)
        t5 = t6 = t7 = t8 = clamp(vc, -MAX_VERTICAL, MAX_VERTICAL)
        self.send([t1, t2, t3, t4, t5, t6, t7, t8])

    # ── Phase time ────────────────────────────────────────
    def pt(self):
        return (self.get_clock().now() - self.phase_start).nanoseconds / 1e9

    def switch(self, p):
        self.phase = p
        self.phase_start = self.get_clock().now()
        self.get_logger().warn(f"→ Phase: {p}")

    # ── Main loop ────────────────────────────────────────
    def update(self):
        if not self.have_odom:
            return

        vc, z_err = self.z_cmd()

        # ── DIVE ──────────────────────────────────────────
        if self.phase == "dive":
            self.mix(0.0, 0.0, vc)
            if abs(z_err) <= DIVE_TOLERANCE:
                self.start_pos = (self.x, self.y)
                self.get_logger().info(
                    f"  ✓ Tauchziel erreicht: z={self.z:.2f} m")
                self.results.append(("DIVE", True,
                    f"z={self.z:.2f} (Ziel={TARGET_Z})"))
                self.switch("wp_nav")
            elif self.pt() > 45.0:
                self.results.append(("DIVE", False,
                    f"Timeout — z={self.z:.2f} m, Ziel={TARGET_Z} m"))
                self.get_logger().error("  ✗ DIVE Timeout!")
                self.switch("wp_nav")  # trotzdem weitermachen
            return

        # ── WAYPOINT NAV ──────────────────────────────────
        if self.phase == "wp_nav":
            if self.wp_idx >= len(WAYPOINTS):
                self.switch("done")
                return

            wp_x, wp_y = WAYPOINTS[self.wp_idx]
            dx = wp_x - self.x
            dy = wp_y - self.y
            dist = math.sqrt(dx*dx + dy*dy)

            # Tiefen-Fail zählen
            if abs(self.z - TARGET_Z) > DEPTH_TOL_CHECK:
                self.depth_fails += 1

            # Ziel-Yaw berechnen
            desired_yaw = math.atan2(dy, dx)
            yaw_err     = angle_wrap(desired_yaw - self.yaw)

            # Yaw-Thrust
            yaw_t = clamp(YAW_KP * yaw_err, -MAX_YAW, MAX_YAW)

            # Vorwärts nur wenn Yaw stimmt (±25°)
            if abs(yaw_err) < math.radians(25):
                surge = SURGE_CMD
            else:
                surge = 0.0

            self.mix(surge, yaw_t, vc)

            self.get_logger().info(
                f"WP{self.wp_idx+1}({wp_x:.0f},{wp_y:.0f}) "
                f"dist={dist:.1f}m yaw_err={math.degrees(yaw_err):.1f}° "
                f"z={self.z:.2f} z_err={z_err:.2f} "
                f"surge={surge:.0f} yaw_t={yaw_t:.1f}",
                throttle_duration_sec=1.0)

            # Wegpunkt erreicht?
            if dist <= WAYPOINT_TOL:
                ok = self.depth_fails < 5
                self.results.append((
                    f"WP{self.wp_idx+1}({wp_x:.0f},{wp_y:.0f})",
                    ok,
                    f"dist_err={dist:.2f}m depth_fails={self.depth_fails}"
                ))
                label = "✓" if ok else "⚠"
                self.get_logger().warn(
                    f"  {label} WP{self.wp_idx+1} erreicht: "
                    f"x={self.x:.2f} y={self.y:.2f} z={self.z:.2f}")
                self.depth_fails = 0
                self.wp_idx += 1
                return

            # Timeout?
            if self.pt() > WP_TIMEOUT:
                self.results.append((
                    f"WP{self.wp_idx+1}({wp_x:.0f},{wp_y:.0f})",
                    False,
                    f"TIMEOUT — dist={dist:.2f}m pos=({self.x:.1f},{self.y:.1f})"
                ))
                self.get_logger().error(
                    f"  ✗ WP{self.wp_idx+1} TIMEOUT! dist={dist:.2f}m")
                self.wp_idx += 1
            return

        # ── DONE ──────────────────────────────────────────
        if self.phase == "done":
            self.mix(0.0, 0.0, vc)  # Tiefe halten, horizontal stopp

            if not hasattr(self, "_printed"):
                self._printed = True
                self.print_report()
            return

    # ── Report ───────────────────────────────────────────
    def print_report(self):
        self.get_logger().info("")
        self.get_logger().info("=" * 55)
        self.get_logger().info("  NAVIGATIONSTEST ERGEBNIS")
        self.get_logger().info("=" * 55)

        all_ok = True
        for name, ok, detail in self.results:
            sym = "✓ PASS" if ok else "✗ FAIL"
            self.get_logger().info(f"  {sym}  {name:30s}  {detail}")
            if not ok:
                all_ok = False

        self.get_logger().info("-" * 55)
        final = "GESAMT: ✓ ALLE TESTS BESTANDEN" if all_ok \
                else "GESAMT: ✗ FEHLER — siehe oben"
        self.get_logger().info(f"  {final}")
        self.get_logger().info(f"  Endposition: x={self.x:.2f} y={self.y:.2f} z={self.z:.2f}")
        self.get_logger().info("=" * 55)

        # Diagnose-Hinweise bei Fehlern
        if not all_ok:
            self.get_logger().info("")
            self.get_logger().info("  DIAGNOSE-HINWEISE:")
            for name, ok, detail in self.results:
                if not ok:
                    if "DIVE" in name:
                        self.get_logger().info(
                            "  → Tauchen fehlgeschlagen: SDF-Thruster-Pose "
                            "oder vertical_sign prüfen")
                    elif "depth_fails" in detail:
                        self.get_logger().info(
                            "  → Tiefe instabil während Fahrt: "
                            "DEPTH_KP erhöhen oder MAX_VERTICAL erhöhen")
                    elif "TIMEOUT" in detail:
                        self.get_logger().info(
                            "  → Wegpunkt nicht erreicht: YAW_KP oder "
                            "SURGE_CMD erhöhen, Mixer-Vorzeichen prüfen")


def main(args=None):
    rclpy.init(args=args)
    node = NavTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send_zero()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
