#!/usr/bin/env python3

import math
import subprocess

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped, PointStamped, PoseStamped
from tf2_ros import TransformBroadcaster


class KinematicGliderController(Node):
    """
    Kinematic waypoint controller for early mapping and RL tests.

    This controller uses the waypoint-controller logic:
      - compute distance to goal
      - compute target heading
      - rotate first
      - move forward only when aligned
      - slow down near goal
      - keep z constant

    It does NOT use propeller/cmd_vel yet.
    Instead, it sets the Gazebo pose directly via /world/<world>/set_pose/blocking.

    Reason:
      The current DAVE Slocum model has no usable cmd_vel interface.
    """

    def __init__(self):
        super().__init__("kinematic_glider_controller")

        self.declare_parameter("world_name", "oceans_waves")
        self.declare_parameter("model_name", "glider_slocum_mechanical_sonar")

        self.declare_parameter("odom_topic", "/model/glider_slocum_mechanical_sonar/odometry_fixed")
        self.declare_parameter("point_goal_topic", "/selected_frontier_goal")
        self.declare_parameter("pose_goal_topic", "/goal_pose")

        self.declare_parameter("frame_id", "world")
        self.declare_parameter("child_frame_id", "base_link")

        self.declare_parameter("update_rate_hz", 2.0)

        self.declare_parameter("initial_x", 4.0)
        self.declare_parameter("initial_y", 0.0)
        self.declare_parameter("initial_z", -1.5)
        self.declare_parameter("initial_yaw", 0.0)

        self.declare_parameter("motion_mode", "demo_waypoints")  # demo_waypoints, external_goal, stop

        self.declare_parameter("goal_tolerance", 0.45)
        self.declare_parameter("slowdown_distance", 1.5)

        self.declare_parameter("max_forward_speed", 0.30)
        self.declare_parameter("min_forward_speed", 0.05)
        self.declare_parameter("forward_kp", 0.35)

        self.declare_parameter("max_yaw_rate", 0.35)
        self.declare_parameter("yaw_kp", 1.0)
        self.declare_parameter("max_yaw_error_for_forward_motion", 0.25)

        # The Slocum visual nose seems to point along local +Y.
        # Therefore world travel direction = yaw + pi/2.
        self.declare_parameter("forward_axis_offset_rad", 1.57079632679)

        self.world_name = self.get_parameter("world_name").value
        self.model_name = self.get_parameter("model_name").value

        self.odom_topic = self.get_parameter("odom_topic").value
        self.point_goal_topic = self.get_parameter("point_goal_topic").value
        self.pose_goal_topic = self.get_parameter("pose_goal_topic").value

        self.frame_id = self.get_parameter("frame_id").value
        self.child_frame_id = self.get_parameter("child_frame_id").value

        self.update_rate_hz = float(self.get_parameter("update_rate_hz").value)
        self.dt = 1.0 / self.update_rate_hz

        self.x = float(self.get_parameter("initial_x").value)
        self.y = float(self.get_parameter("initial_y").value)
        self.z = float(self.get_parameter("initial_z").value)
        self.yaw = float(self.get_parameter("initial_yaw").value)

        self.motion_mode = self.get_parameter("motion_mode").value

        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.slowdown_distance = float(self.get_parameter("slowdown_distance").value)

        self.max_forward_speed = float(self.get_parameter("max_forward_speed").value)
        self.min_forward_speed = float(self.get_parameter("min_forward_speed").value)
        self.forward_kp = float(self.get_parameter("forward_kp").value)

        self.max_yaw_rate = float(self.get_parameter("max_yaw_rate").value)
        self.yaw_kp = float(self.get_parameter("yaw_kp").value)
        self.max_yaw_error_for_forward_motion = float(
            self.get_parameter("max_yaw_error_for_forward_motion").value
        )

        self.forward_axis_offset = float(self.get_parameter("forward_axis_offset_rad").value)

        self.external_goal = None

        # Demo route without automatic return to start.
        # It drives forward, then turns, then drives to the next point.
        self.demo_goals = [
            (8.0, 0.0),
            (8.0, 4.0),
            (4.0, 4.0),
        ]
        self.demo_goal_idx = 0
        self.demo_finished = False

        self.odom_pub = self.create_publisher(Odometry, self.odom_topic, 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.point_goal_sub = self.create_subscription(
            PointStamped,
            self.point_goal_topic,
            self.point_goal_callback,
            10
        )

        self.pose_goal_sub = self.create_subscription(
            PoseStamped,
            self.pose_goal_topic,
            self.pose_goal_callback,
            10
        )

        self.timer = self.create_timer(self.dt, self.update)

        self.get_logger().info("Kinematic Waypoint Controller started")
        self.get_logger().info(f"World: {self.world_name}")
        self.get_logger().info(f"Model: {self.model_name}")
        self.get_logger().info(f"Mode: {self.motion_mode}")
        self.get_logger().info(f"Odom: {self.odom_topic}")
        self.get_logger().info(f"Point goal topic: {self.point_goal_topic}")
        self.get_logger().info(f"Pose goal topic: {self.pose_goal_topic}")

    def point_goal_callback(self, msg: PointStamped):
        self.external_goal = (msg.point.x, msg.point.y)
        self.motion_mode = "external_goal"
        self.get_logger().info(f"New PointStamped goal: x={msg.point.x:.2f}, y={msg.point.y:.2f}")

    def pose_goal_callback(self, msg: PoseStamped):
        self.external_goal = (msg.pose.position.x, msg.pose.position.y)
        self.motion_mode = "external_goal"
        self.get_logger().info(
            f"New PoseStamped goal: x={msg.pose.position.x:.2f}, y={msg.pose.position.y:.2f}"
        )

    @staticmethod
    def normalize_angle(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    @staticmethod
    def clamp(value, min_value, max_value):
        return max(min(value, max_value), min_value)

    @staticmethod
    def yaw_to_quaternion(yaw):
        half = 0.5 * yaw
        return 0.0, 0.0, math.sin(half), math.cos(half)

    def get_goal(self):
        if self.motion_mode == "external_goal" and self.external_goal is not None:
            return self.external_goal

        if self.motion_mode == "demo_waypoints":
            if self.demo_finished:
                return None
            return self.demo_goals[self.demo_goal_idx]

        return None

    def compute_motion_step(self):
        goal = self.get_goal()

        if goal is None:
            return 0.0, 0.0, 0.0, True

        goal_x, goal_y = goal

        dx = goal_x - self.x
        dy = goal_y - self.y
        distance = math.sqrt(dx * dx + dy * dy)

        if distance <= self.goal_tolerance:
            if self.motion_mode == "demo_waypoints":
                if self.demo_goal_idx < len(self.demo_goals) - 1:
                    self.demo_goal_idx += 1
                    next_goal = self.demo_goals[self.demo_goal_idx]
                    self.get_logger().info(
                        f"Goal reached. Next demo goal: x={next_goal[0]:.2f}, y={next_goal[1]:.2f}"
                    )
                else:
                    self.demo_finished = True
                    self.get_logger().info("Final demo goal reached. Stopping.")
                return 0.0, 0.0, 0.0, True

            return 0.0, 0.0, 0.0, True

        desired_travel_yaw = math.atan2(dy, dx)

        # Model front axis correction.
        desired_model_yaw = desired_travel_yaw - self.forward_axis_offset

        yaw_error = self.normalize_angle(desired_model_yaw - self.yaw)

        yaw_rate_cmd = self.yaw_kp * yaw_error
        yaw_rate_cmd = self.clamp(yaw_rate_cmd, -self.max_yaw_rate, self.max_yaw_rate)

        self.yaw = self.normalize_angle(self.yaw + yaw_rate_cmd * self.dt)

        forward_speed = 0.0

        if abs(yaw_error) <= self.max_yaw_error_for_forward_motion:
            forward_speed = self.forward_kp * distance

            if distance < self.slowdown_distance:
                forward_speed *= distance / self.slowdown_distance

            forward_speed = self.clamp(
                forward_speed,
                self.min_forward_speed,
                self.max_forward_speed
            )

            travel_yaw = self.yaw + self.forward_axis_offset

            step = min(forward_speed * self.dt, distance)
            self.x += step * math.cos(travel_yaw)
            self.y += step * math.sin(travel_yaw)

        self.get_logger().info(
            f"goal=({goal_x:.2f},{goal_y:.2f}) "
            f"pos=({self.x:.2f},{self.y:.2f}) "
            f"dist={distance:.2f} yaw_error={yaw_error:.2f} "
            f"v={forward_speed:.2f} yaw_rate={yaw_rate_cmd:.2f}",
            throttle_duration_sec=1.0
        )

        return forward_speed, yaw_rate_cmd, distance, False

    def set_gazebo_pose(self):
        qx, qy, qz, qw = self.yaw_to_quaternion(self.yaw)

        req = (
            f'name: "{self.model_name}" '
            f'position {{ x: {self.x} y: {self.y} z: {self.z} }} '
            f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }}'
        )

        service = f"/world/{self.world_name}/set_pose"

        cmd = [
            "gz", "service",
            "-s", service,
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "2000",
            "--req", req,
        ]

        try:
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False
            )
        except subprocess.TimeoutExpired:
            self.get_logger().warn("Gazebo set_pose service timeout", throttle_duration_sec=2.0)

    def publish_odometry_and_tf(self, forward_speed, yaw_rate):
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

        msg.twist.twist.linear.x = forward_speed
        msg.twist.twist.angular.z = yaw_rate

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

    def update(self):
        forward_speed, yaw_rate, _, _ = self.compute_motion_step()
        self.set_gazebo_pose()
        self.publish_odometry_and_tf(forward_speed, yaw_rate)


def main(args=None):
    rclpy.init(args=args)
    node = KinematicGliderController()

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
