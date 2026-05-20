#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from std_msgs.msg import Float64


class BlueROVBehaviorDemo(Node):
    def __init__(self):
        super().__init__("bluerov_behavior_demo")

        self.declare_parameter("model_name", "bluerov2_heavy")
        self.declare_parameter("target_z", -10.0)
        self.declare_parameter("vertical_sign", -1.0)

        self.declare_parameter("depth_kp", 8.0)
        self.declare_parameter("max_vertical_cmd", 35.0)

        self.declare_parameter("surge_cmd", 25.0)
        self.declare_parameter("sway_cmd", 25.0)

        self.declare_parameter("dive_tolerance", 0.8)
        self.declare_parameter("dive_timeout", 45.0)

        self.declare_parameter("hold_after_dive_duration", 5.0)
        self.declare_parameter("forward_duration", 12.0)
        self.declare_parameter("hold_after_forward_duration", 5.0)
        self.declare_parameter("side_duration", 12.0)
        self.declare_parameter("hold_after_side_duration", 5.0)

        self.model_name = self.get_parameter("model_name").value
        self.target_z = float(self.get_parameter("target_z").value)
        self.vertical_sign = float(self.get_parameter("vertical_sign").value)

        self.depth_kp = float(self.get_parameter("depth_kp").value)
        self.max_vertical_cmd = float(self.get_parameter("max_vertical_cmd").value)

        self.surge_cmd = float(self.get_parameter("surge_cmd").value)
        self.sway_cmd = float(self.get_parameter("sway_cmd").value)

        self.dive_tolerance = float(self.get_parameter("dive_tolerance").value)
        self.dive_timeout = float(self.get_parameter("dive_timeout").value)

        self.hold_after_dive_duration = float(self.get_parameter("hold_after_dive_duration").value)
        self.forward_duration = float(self.get_parameter("forward_duration").value)
        self.hold_after_forward_duration = float(self.get_parameter("hold_after_forward_duration").value)
        self.side_duration = float(self.get_parameter("side_duration").value)
        self.hold_after_side_duration = float(self.get_parameter("hold_after_side_duration").value)

        self.odom_topic = f"/model/{self.model_name}/odometry"

        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.have_odom = False

        self.phase = "dive"
        self.phase_start = self.get_clock().now()

        self.thruster_pubs = []
        for i in range(1, 9):
            topic = f"/model/{self.model_name}/joint/thruster{i}_joint/cmd_thrust"
            self.thruster_pubs.append(self.create_publisher(Float64, topic, 10))

        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, 10)
        self.timer = self.create_timer(0.1, self.update)

        self.get_logger().info("BlueROV behavior demo started")
        self.get_logger().info(f"Odometry: {self.odom_topic}")
        self.get_logger().info(f"Target z: {self.target_z:.2f}")
        self.get_logger().info(f"Vertical sign: {self.vertical_sign:.1f}")
        self.get_logger().info("Sequence: dive -> hold -> forward -> hold -> side -> hold -> stop/depth-hold")

    def odom_cb(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.z = msg.pose.pose.position.z
        self.have_odom = True

    @staticmethod
    def clamp(value, low, high):
        return max(low, min(high, value))

    def phase_time(self):
        return (self.get_clock().now() - self.phase_start).nanoseconds / 1e9

    def switch_phase(self, new_phase):
        self.phase = new_phase
        self.phase_start = self.get_clock().now()
        self.get_logger().warn(f"Switching to phase: {new_phase}")

    def publish_thrusters(self, t1, t2, t3, t4, t5, t6, t7, t8):
        values = [t1, t2, t3, t4, t5, t6, t7, t8]
        for pub, val in zip(self.thruster_pubs, values):
            msg = Float64()
            msg.data = float(val)
            pub.publish(msg)

    def compute_z_cmd(self):
        z_error = self.target_z - self.z
        raw = self.depth_kp * z_error
        limited = self.clamp(raw, -self.max_vertical_cmd, self.max_vertical_cmd)
        z_cmd = self.vertical_sign * limited
        return z_error, z_cmd

    def publish_mixed_command(self, surge, sway, z_cmd):
        # Aktuell getestete funktionierende Mischung:
        # surge=25 -> Bewegung in eine Hauptfahrtrichtung
        # sway=25  -> Bewegung quer/seitlich
        t1 = surge + sway
        t2 = -surge + sway
        t3 = surge - sway
        t4 = -surge - sway

        # Vertikal: bei deinem Modell funktioniert vertical_sign=-1 mit gleichen 5-8.
        t5 = z_cmd
        t6 = z_cmd
        t7 = z_cmd
        t8 = z_cmd

        self.publish_thrusters(t1, t2, t3, t4, t5, t6, t7, t8)
        return [t1, t2, t3, t4, t5, t6, t7, t8]

    def update(self):
        if not self.have_odom:
            self.get_logger().info("Waiting for odometry...", throttle_duration_sec=2.0)
            return

        z_error, z_cmd = self.compute_z_cmd()

        surge = 0.0
        sway = 0.0

        if self.phase == "dive":
            if abs(z_error) <= self.dive_tolerance or self.phase_time() >= self.dive_timeout:
                self.switch_phase("hold_after_dive")

        elif self.phase == "hold_after_dive":
            if self.phase_time() >= self.hold_after_dive_duration:
                self.switch_phase("forward")

        elif self.phase == "forward":
            surge = self.surge_cmd
            if self.phase_time() >= self.forward_duration:
                self.switch_phase("hold_after_forward")

        elif self.phase == "hold_after_forward":
            if self.phase_time() >= self.hold_after_forward_duration:
                self.switch_phase("side")

        elif self.phase == "side":
            sway = self.sway_cmd
            if self.phase_time() >= self.side_duration:
                self.switch_phase("hold_after_side")

        elif self.phase == "hold_after_side":
            if self.phase_time() >= self.hold_after_side_duration:
                self.switch_phase("stop")

        elif self.phase == "stop":
            # Wichtig: nicht auftauchen lassen.
            # Horizontal stoppen, aber Tiefe weiter halten.
            surge = 0.0
            sway = 0.0

        thr = self.publish_mixed_command(surge, sway, z_cmd)

        self.get_logger().info(
            f"phase={self.phase} pos=({self.x:.2f},{self.y:.2f},{self.z:.2f}) "
            f"z_error={z_error:.2f} z_cmd={z_cmd:.1f} surge={surge:.1f} sway={sway:.1f} "
            f"thr=[{thr[0]:.1f},{thr[1]:.1f},{thr[2]:.1f},{thr[3]:.1f},"
            f"{thr[4]:.1f},{thr[5]:.1f},{thr[6]:.1f},{thr[7]:.1f}]",
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = BlueROVBehaviorDemo()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                node.publish_thrusters(0, 0, 0, 0, 0, 0, 0, 0)
        except Exception:
            pass

        try:
            node.destroy_node()
        except Exception:
            pass

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
