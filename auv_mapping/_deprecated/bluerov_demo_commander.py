#!/usr/bin/env python3
"""
bluerov_demo_commander.py  –  improved version
===============================================
Ablauf:
  Phase 0 –  0..6 s   Abtauchen: linear.z negativ damit Depth-Hold
                       übernimmt und das AUV auf target_z sinkt.
  Phase 1 –  6..14 s  Vorwärtsfahrt (Depth-Hold hält die Tiefe).
  Phase 2 – 14..20 s  Kurve (yaw).
  Phase 3 – 20..28 s  Vorwärts 2.
  Phase 4 – 28..34 s  Rückwärts.
  Phase 5 – 34 s+     Stop (Depth-Hold hält weiterhin die Tiefe im
                       cmd_vel_to_bluerov_thrusters Node).

WICHTIG: linear.z = -1.0 ist NUR ein Hinweis an den Thruster-Node.
Der echte Tiefenregler sitzt in cmd_vel_to_bluerov_thrusters.py.
Dieser Commander gibt nur den Startimpuls zum Abtauchen.
"""

import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class BlueROVDemoCommander(Node):

    def __init__(self):
        super().__init__("bluerov_demo_commander")

        self.declare_parameter("cmd_vel_topic", "/model/bluerov2_heavy/cmd_vel")
        self.declare_parameter("rate_hz", 10.0)

        self.cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        self.rate_hz       = float(self.get_parameter("rate_hz").value)

        self.pub         = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.start_time  = time.time()
        self.timer       = self.create_timer(1.0 / self.rate_hz, self.update)

        self.get_logger().info("BlueROV demo commander (improved) started")
        self.get_logger().info(f"  topic : {self.cmd_vel_topic}")
        self.get_logger().info("  Phase 0: Abtauchen …")

    def update(self):
        elapsed = time.time() - self.start_time
        cmd     = Twist()

        # ── Phase 0: Abtauchen ────────────────────────────────────────────────
        # linear.z = -1.0 → Thruster-Node berechnet heave nach unten.
        # Der Depth-Hold-Regler übernimmt sobald target_z erreicht ist.
        if elapsed < 6.0:
            cmd.linear.z  = -1.0   # ← NEU: Tauchbefehl
            cmd.linear.x  = 0.0
            cmd.angular.z = 0.0
            phase = "dive ↓"

        # ── Phase 1: Vorwärts ─────────────────────────────────────────────────
        elif elapsed < 14.0:
            cmd.linear.x  = 0.35
            cmd.linear.z  = 0.0    # Depth-Hold übernimmt automatisch
            cmd.angular.z = 0.0
            phase = "forward →"

        # ── Phase 2: Kurve ────────────────────────────────────────────────────
        elif elapsed < 20.0:
            cmd.linear.x  = 0.0
            cmd.linear.z  = 0.0
            cmd.angular.z = 0.4
            phase = "yaw ↻"

        # ── Phase 3: Vorwärts 2 ───────────────────────────────────────────────
        elif elapsed < 28.0:
            cmd.linear.x  = 0.30
            cmd.linear.z  = 0.0
            cmd.angular.z = 0.0
            phase = "forward 2 →"

        # ── Phase 4: Rückwärts ────────────────────────────────────────────────
        elif elapsed < 34.0:
            cmd.linear.x  = -0.25
            cmd.linear.z  =  0.0
            cmd.angular.z =  0.0
            phase = "backward ←"

        # ── Phase 5: Stop ─────────────────────────────────────────────────────
        else:
            cmd.linear.x  = 0.0
            cmd.linear.z  = 0.0
            cmd.angular.z = 0.0
            phase = "stop ■"

        self.pub.publish(cmd)

        self.get_logger().info(
            f"t={elapsed:.1f}s  phase={phase:<12}  "
            f"x={cmd.linear.x:+.2f}  z={cmd.linear.z:+.2f}  "
            f"yaw={cmd.angular.z:+.2f}",
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = BlueROVDemoCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Sicherheitsstopp
        stop = Twist()
        node.pub.publish(stop)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()