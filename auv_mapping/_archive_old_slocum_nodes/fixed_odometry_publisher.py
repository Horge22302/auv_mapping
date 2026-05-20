#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class FixedOdometryPublisher(Node):
    def __init__(self):
        super().__init__("fixed_odometry_publisher")

        self.declare_parameter("odom_topic", "/model/glider_slocum_mechanical_sonar/odometry_fixed")
        self.declare_parameter("frame_id", "world")
        self.declare_parameter("child_frame_id", "base_link")

        self.declare_parameter("x", 4.0)
        self.declare_parameter("y", 0.0)
        self.declare_parameter("z", -1.5)
        self.declare_parameter("yaw", 0.0)
        self.declare_parameter("publish_rate_hz", 20.0)

        self.odom_topic = self.get_parameter("odom_topic").value
        self.frame_id = self.get_parameter("frame_id").value
        self.child_frame_id = self.get_parameter("child_frame_id").value

        self.x = float(self.get_parameter("x").value)
        self.y = float(self.get_parameter("y").value)
        self.z = float(self.get_parameter("z").value)
        self.yaw = float(self.get_parameter("yaw").value)

        rate = float(self.get_parameter("publish_rate_hz").value)

        self.odom_pub = self.create_publisher(Odometry, self.odom_topic, 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.timer = self.create_timer(1.0 / rate, self.publish)

        self.get_logger().info("Fixed odometry publisher started")
        self.get_logger().info(f"Publishing: {self.odom_topic}")
        self.get_logger().info(f"Pose: x={self.x}, y={self.y}, z={self.z}, yaw={self.yaw}")

    @staticmethod
    def yaw_to_quaternion(yaw):
        half = 0.5 * yaw
        return 0.0, 0.0, math.sin(half), math.cos(half)

    def publish(self):
        qx, qy, qz, qw = self.yaw_to_quaternion(self.yaw)
        stamp = self.get_clock().now().to_msg()

        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        msg.child_frame_id = self.child_frame_id

        msg.pose.pose.position.x = self.x
        msg.pose.pose.position.y = self.y
        msg.pose.pose.position.z = self.z
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw

        self.odom_pub.publish(msg)

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.frame_id
        tf.child_frame_id = self.child_frame_id
        tf.transform.translation.x = self.x
        tf.transform.translation.y = self.y
        tf.transform.translation.z = self.z
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw

        self.tf_broadcaster.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = FixedOdometryPublisher()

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
