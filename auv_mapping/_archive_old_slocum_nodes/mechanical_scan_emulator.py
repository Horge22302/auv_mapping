#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class MechanicalScanEmulator(Node):
    """
    Converts a raw 360 degree LaserScan into a rotating narrow-sector LaserScan.
    This approximates a mechanical scanning sonar for first mapping and RL tests.
    """

    def __init__(self):
        super().__init__("mechanical_scan_emulator")

        self.declare_parameter(
            "input_scan_topic",
            "/model/glider_slocum_mechanical_sonar/mechanical_sonar_raw_360"
        )
        self.declare_parameter(
            "output_scan_topic",
            "/model/glider_slocum_mechanical_sonar/scanning_sonar"
        )
        self.declare_parameter("frame_id", "mechanical_sonar_link")

        self.declare_parameter("sweep_rate_deg_s", 30.0)
        self.declare_parameter("beam_width_deg", 6.0)
        self.declare_parameter("output_samples", 7)
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("scan_min_angle_deg", -180.0)
        self.declare_parameter("scan_max_angle_deg", 180.0)

        self.input_topic = self.get_parameter("input_scan_topic").value
        self.output_topic = self.get_parameter("output_scan_topic").value
        self.frame_id = self.get_parameter("frame_id").value

        self.sweep_rate = math.radians(float(self.get_parameter("sweep_rate_deg_s").value))
        self.beam_width = math.radians(float(self.get_parameter("beam_width_deg").value))
        self.output_samples = int(self.get_parameter("output_samples").value)
        self.publish_rate = float(self.get_parameter("publish_rate_hz").value)

        self.scan_min = math.radians(float(self.get_parameter("scan_min_angle_deg").value))
        self.scan_max = math.radians(float(self.get_parameter("scan_max_angle_deg").value))

        if self.output_samples < 1:
            self.output_samples = 1

        self.latest_scan = None
        self.current_angle = self.scan_min
        self.direction = 1.0

        self.sub = self.create_subscription(
            LaserScan,
            self.input_topic,
            self.scan_callback,
            10
        )

        self.pub = self.create_publisher(
            LaserScan,
            self.output_topic,
            10
        )

        self.timer = self.create_timer(
            1.0 / self.publish_rate,
            self.timer_callback
        )

        self.get_logger().info("Mechanical scan emulator started")
        self.get_logger().info(f"Input scan:  {self.input_topic}")
        self.get_logger().info(f"Output scan: {self.output_topic}")
        self.get_logger().info(
            f"Sweep: {math.degrees(self.scan_min):.1f} deg to {math.degrees(self.scan_max):.1f} deg"
        )
        self.get_logger().info(f"Sweep rate: {math.degrees(self.sweep_rate):.1f} deg/s")
        self.get_logger().info(f"Beam width: {math.degrees(self.beam_width):.1f} deg")

    def scan_callback(self, msg: LaserScan):
        self.latest_scan = msg

    @staticmethod
    def normalize_angle(angle: float) -> float:
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    @staticmethod
    def sample_raw_scan(raw: LaserScan, angle: float) -> float:
        if raw.angle_increment == 0.0:
            return float("inf")

        index = int(round((angle - raw.angle_min) / raw.angle_increment))

        if index < 0 or index >= len(raw.ranges):
            return float("inf")

        return raw.ranges[index]

    def timer_callback(self):
        if self.latest_scan is None:
            return

        dt = 1.0 / self.publish_rate

        self.current_angle += self.direction * self.sweep_rate * dt

        if self.current_angle >= self.scan_max:
            self.current_angle = self.scan_max
            self.direction = -1.0
        elif self.current_angle <= self.scan_min:
            self.current_angle = self.scan_min
            self.direction = 1.0

        raw = self.latest_scan

        out = LaserScan()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.frame_id

        if self.output_samples == 1:
            out.angle_min = self.current_angle
            out.angle_max = self.current_angle
            out.angle_increment = 0.0
            sample_angles = [self.current_angle]
        else:
            out.angle_min = self.current_angle - 0.5 * self.beam_width
            out.angle_max = self.current_angle + 0.5 * self.beam_width
            out.angle_increment = self.beam_width / float(self.output_samples - 1)
            sample_angles = [
                out.angle_min + i * out.angle_increment
                for i in range(self.output_samples)
            ]

        out.time_increment = 0.0
        out.scan_time = dt
        out.range_min = raw.range_min
        out.range_max = raw.range_max

        out.ranges = [
            self.sample_raw_scan(raw, self.normalize_angle(angle))
            for angle in sample_angles
        ]

        out.intensities = []

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = MechanicalScanEmulator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
