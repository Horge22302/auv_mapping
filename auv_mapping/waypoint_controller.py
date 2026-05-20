#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist, PointStamped
from nav_msgs.msg import Odometry, OccupancyGrid


class WaypointController(Node):
    def __init__(self):
        super().__init__("waypoint_controller")

        # Topics
        self.declare_parameter("pose_topic", "/model/bluerov2_heavy/odometry")
        self.declare_parameter("goal_topic", "/next_waypoint")
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("cmd_vel_topic", "/model/bluerov2_heavy/cmd_vel")

        # Horizontal navigation
        self.declare_parameter("goal_tolerance", 1.5)
        self.declare_parameter("slowdown_distance", 3.0)

        self.declare_parameter("max_forward_speed", 0.55)
        self.declare_parameter("min_forward_speed", 0.10)
        self.declare_parameter("forward_kp", 0.30)

        self.declare_parameter("max_yaw_rate", 0.45)
        self.declare_parameter("yaw_kp", 0.8)
        self.declare_parameter("max_yaw_error_for_forward_motion", 0.60)

        # Depth control
        self.declare_parameter("depth_kp", 0.12)
        self.declare_parameter("max_vertical_speed", 0.18)
        self.declare_parameter("depth_tolerance", 1.0)
        self.declare_parameter("default_target_depth", -90.0)

        # Goal / behavior
        self.declare_parameter("goal_timeout", 10.0)
        self.declare_parameter("control_rate", 10.0)
        self.declare_parameter("stop_without_goal", True)
        self.declare_parameter("enable_motion", True)

        # Mechanical sonar behavior
        self.declare_parameter("bootstrap_scan_without_goal", True)
        self.declare_parameter("bootstrap_yaw_rate", 0.20)

        self.declare_parameter("wait_at_goal", True)
        self.declare_parameter("wait_at_goal_duration", 5.0)
        self.declare_parameter("wait_at_goal_yaw_rate", 0.18)

        # No-goal escape
        self.declare_parameter("enable_no_goal_escape", True)
        self.declare_parameter("no_goal_escape_after", 10.0)
        self.declare_parameter("no_goal_escape_duration", 4.0)
        self.declare_parameter("no_goal_escape_reverse_speed", -0.18)
        self.declare_parameter("no_goal_escape_yaw_rate", 0.35)

        # Local obstacle check
        self.declare_parameter("enable_local_obstacle_check", True)
        self.declare_parameter("occupied_threshold", 50)
        self.declare_parameter("treat_unknown_as_obstacle", False)

        self.declare_parameter("lookahead_distance", 4.0)
        self.declare_parameter("safety_width", 3.0)
        self.declare_parameter("obstacle_cell_trigger_count", 2)

        # Simple recovery
        self.declare_parameter("recovery_reverse_speed", -0.18)
        self.declare_parameter("recovery_yaw_rate", 0.35)
        self.declare_parameter("recovery_duration", 3.5)
        self.declare_parameter("recovery_cooldown", 2.0)

        # Stuck detection
        self.declare_parameter("min_cmd_x_for_stuck_detection", 0.10)
        self.declare_parameter("min_yaw_error_for_stuck_skip", 1.20)
        self.declare_parameter("stuck_min_distance", 4.0)
        self.declare_parameter("debug_goal_switching", True)
        self.declare_parameter("enable_stuck_detection", True)
        self.declare_parameter("stuck_check_interval", 8.0)
        self.declare_parameter("min_progress_distance", 0.6)

        p = self.get_parameter

        self.pose_topic = p("pose_topic").value
        self.goal_topic = p("goal_topic").value
        self.map_topic = p("map_topic").value
        self.cmd_vel_topic = p("cmd_vel_topic").value

        self.goal_tolerance = float(p("goal_tolerance").value)
        self.slowdown_distance = float(p("slowdown_distance").value)

        self.max_forward_speed = float(p("max_forward_speed").value)
        self.min_forward_speed = float(p("min_forward_speed").value)
        self.forward_kp = float(p("forward_kp").value)

        self.max_yaw_rate = float(p("max_yaw_rate").value)
        self.yaw_kp = float(p("yaw_kp").value)
        self.max_yaw_error_for_forward_motion = float(
            p("max_yaw_error_for_forward_motion").value
        )

        self.depth_kp = float(p("depth_kp").value)
        self.max_vertical_speed = float(p("max_vertical_speed").value)
        self.depth_tolerance = float(p("depth_tolerance").value)
        self.default_target_depth = float(p("default_target_depth").value)

        self.goal_timeout = float(p("goal_timeout").value)
        self.control_rate = float(p("control_rate").value)
        self.stop_without_goal = bool(p("stop_without_goal").value)
        self.enable_motion = bool(p("enable_motion").value)

        self.bootstrap_scan_without_goal = bool(p("bootstrap_scan_without_goal").value)
        self.bootstrap_yaw_rate = float(p("bootstrap_yaw_rate").value)

        self.wait_at_goal = bool(p("wait_at_goal").value)
        self.wait_at_goal_duration = float(p("wait_at_goal_duration").value)
        self.wait_at_goal_yaw_rate = float(p("wait_at_goal_yaw_rate").value)

        self.enable_no_goal_escape = bool(p("enable_no_goal_escape").value)
        self.no_goal_escape_after = float(p("no_goal_escape_after").value)
        self.no_goal_escape_duration = float(p("no_goal_escape_duration").value)
        self.no_goal_escape_reverse_speed = float(p("no_goal_escape_reverse_speed").value)
        self.no_goal_escape_yaw_rate = float(p("no_goal_escape_yaw_rate").value)

        self.enable_local_obstacle_check = bool(p("enable_local_obstacle_check").value)
        self.occupied_threshold = int(p("occupied_threshold").value)
        self.treat_unknown_as_obstacle = bool(p("treat_unknown_as_obstacle").value)

        self.lookahead_distance = float(p("lookahead_distance").value)
        self.safety_width = float(p("safety_width").value)
        self.obstacle_cell_trigger_count = int(p("obstacle_cell_trigger_count").value)

        self.recovery_reverse_speed = float(p("recovery_reverse_speed").value)
        self.recovery_yaw_rate = float(p("recovery_yaw_rate").value)
        self.recovery_duration = float(p("recovery_duration").value)
        self.recovery_cooldown = float(p("recovery_cooldown").value)

        self.enable_stuck_detection = bool(p("enable_stuck_detection").value)
        self.min_cmd_x_for_stuck = float(p("min_cmd_x_for_stuck_detection").value)
        self.min_yaw_error_for_stuck_skip = float(p("min_yaw_error_for_stuck_skip").value)
        self.stuck_min_distance = float(p("stuck_min_distance").value)
        self.debug_goal_switching = bool(p("debug_goal_switching").value)
        self.stuck_check_interval = float(p("stuck_check_interval").value)
        self.min_progress_distance = float(p("min_progress_distance").value)

        # State
        self.current_pose = None
        self.current_goal = None
        self.last_goal_time = None

        self.map_msg = None
        self.map_grid = None

        self.no_goal_since = None
        self.no_goal_escape_until = None

        self.recovery_active_until = None
        self.last_recovery_time = None

        self.last_progress_check_time = None
        self.last_progress_distance = None

        self.goal_wait_until = None
        self.last_goal_xy = None

        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 1)

        self.create_subscription(Odometry, self.pose_topic, self.pose_callback, 10)
        self.create_subscription(PointStamped, self.goal_topic, self.goal_callback, 10)
        self.create_subscription(OccupancyGrid, self.map_topic, self.map_callback, 1)

        self.create_timer(1.0 / max(self.control_rate, 1.0), self.timer_callback)

        self.get_logger().info("WaypointController (ROS2) started")
        self.get_logger().info(f"  pose:    {self.pose_topic}")
        self.get_logger().info(f"  goal:    {self.goal_topic}")
        self.get_logger().info(f"  map:     {self.map_topic}")
        self.get_logger().info(f"  cmd_vel: {self.cmd_vel_topic}")
        self.get_logger().info(f"  depth:   {self.default_target_depth} m  motion: {self.enable_motion}")
        self.get_logger().info(
            f"  local_obstacle_check={self.enable_local_obstacle_check}, "
            f"stuck_detection={self.enable_stuck_detection}, wait_at_goal={self.wait_at_goal}"
        )

    # --------------------------------------------------
    # Callbacks
    # --------------------------------------------------

    def pose_callback(self, msg):
        self.current_pose = msg.pose.pose

    def goal_callback(self, msg):
        self.current_goal = msg
        self.last_goal_time = self.get_clock().now()
        self.no_goal_since = None
        self.no_goal_escape_until = None

        gx = msg.point.x
        gy = msg.point.y

        if self.last_goal_xy is None:
            self.last_goal_xy = (gx, gy)
            self.goal_wait_until = None
            return

        old_x, old_y = self.last_goal_xy
        if math.hypot(gx - old_x, gy - old_y) > 1.0:
            self.goal_wait_until = None
            self.last_goal_xy = (gx, gy)

    def map_callback(self, msg):
        self.map_msg = msg
        if msg.info.width > 0 and msg.info.height > 0:
            self.map_grid = np.array(msg.data, dtype=np.int16).reshape(
                (msg.info.height, msg.info.width)
            )

    # --------------------------------------------------
    # Main timer
    # --------------------------------------------------

    def timer_callback(self):
        cmd = self.compute_command()

        if self.enable_motion:
            self.cmd_pub.publish(cmd)

    def compute_command(self):
        cmd = Twist()

        if self.current_pose is None:
            self.get_logger().info("Waiting for pose…", throttle_duration_sec=2.0)
            return cmd

        if self.current_goal is None:
            return self.compute_no_goal_command()

        if self.goal_is_stale():
            self.get_logger().warn(
                "Goal stale — bootstrap scanning",
                throttle_duration_sec=2.0
            )
            return self.compute_bootstrap_scan_command()

        robot_x = self.current_pose.position.x
        robot_y = self.current_pose.position.y
        robot_z = self.current_pose.position.z

        goal_x = self.current_goal.point.x
        goal_y = self.current_goal.point.y
        goal_z = self.current_goal.point.z

        yaw = self.get_yaw_from_pose(self.current_pose)

        dx = goal_x - robot_x
        dy = goal_y - robot_y

        distance_xy = math.hypot(dx, dy)
        target_yaw = math.atan2(dy, dx)
        yaw_error = self.normalize_angle(target_yaw - yaw)

        depth_error = goal_z - robot_z

        # Active recovery has priority.
        if self.is_recovery_active():
            cmd.linear.x = self.recovery_reverse_speed
            cmd.linear.z = self.compute_vertical_speed(depth_error)
            cmd.angular.z = self.recovery_yaw_rate

            self.get_logger().warn(
                f"Recovery active: reversing/turning dist={distance_xy:.2f} "
                f"cmd_x={cmd.linear.x:.2f} cmd_yaw={cmd.angular.z:.2f}",
                throttle_duration_sec=1.0
            )
            return cmd

        # Goal reached.
        if distance_xy <= self.goal_tolerance:
            return self.compute_goal_reached_command(depth_error, distance_xy)

        # Yaw control — computed here so detect_stuck and obstacle checks can use these values.
        yaw_rate = self.clamp(
            self.yaw_kp * yaw_error, -self.max_yaw_rate, self.max_yaw_rate
        )

        # Forward speed — zero when yaw alignment error is large (turn first, then drive).
        if abs(yaw_error) > self.max_yaw_error_for_forward_motion:
            forward_speed = 0.0
        else:
            forward_speed = self.forward_kp * distance_xy
            if distance_xy < self.slowdown_distance:
                forward_speed *= distance_xy / max(self.slowdown_distance, 0.01)
            forward_speed = self.clamp(
                forward_speed, self.min_forward_speed, self.max_forward_speed
            )

        # Local obstacle check in front of robot.
        obstacle_ahead, obstacle_count, checked_count = self.check_obstacle_ahead(
            robot_x, robot_y, yaw
        )

        if obstacle_ahead:
            self.start_recovery(
                f"obstacle ahead: {obstacle_count}/{checked_count} occupied cells"
            )
            cmd.linear.x = self.recovery_reverse_speed
            cmd.linear.z = self.compute_vertical_speed(depth_error)
            cmd.angular.z = self.recovery_yaw_rate
            return cmd

        # Stuck detection — needs forward_speed and yaw_error to skip false positives.
        if self.detect_stuck(distance_xy, forward_speed, abs(yaw_error)):
            self.start_recovery("stuck detection: insufficient progress")
            cmd.linear.x = self.recovery_reverse_speed
            cmd.linear.z = self.compute_vertical_speed(depth_error)
            cmd.angular.z = self.recovery_yaw_rate
            return cmd

        cmd.angular.z = yaw_rate
        cmd.linear.x = forward_speed
        cmd.linear.z = self.compute_vertical_speed(depth_error)

        self.get_logger().info(
            f"WP control: dist={distance_xy:.2f}m yaw_err={math.degrees(yaw_error):.1f}° "
            f"depth_err={depth_error:.2f}m obs={obstacle_count}/{checked_count} "
            f"cmd_x={cmd.linear.x:.2f} cmd_z={cmd.linear.z:.2f} cmd_yaw={cmd.angular.z:.2f}",
            throttle_duration_sec=1.0
        )

        return cmd

    # --------------------------------------------------
    # Goal reached / wait for mechanical scan
    # --------------------------------------------------

    def compute_goal_reached_command(self, depth_error, distance_xy):
        cmd = Twist()
        cmd.linear.z = self.compute_vertical_speed(depth_error)

        if not self.wait_at_goal:
            self.get_logger().info(
                f"Goal reached dist={distance_xy:.2f}m",
                throttle_duration_sec=1.0
            )
            self.reset_progress_tracking()
            return cmd

        now = self.get_clock().now()

        if self.goal_wait_until is None:
            self.goal_wait_until = now.nanoseconds * 1e-9 + self.wait_at_goal_duration
            self.get_logger().info(
                f"Goal reached dist={distance_xy:.2f}m — waiting/scanning "
                f"{self.wait_at_goal_duration:.1f}s",
                throttle_duration_sec=1.0
            )

        now_sec = now.nanoseconds * 1e-9

        if now_sec < self.goal_wait_until:
            cmd.angular.z = self.wait_at_goal_yaw_rate
            cmd.linear.x = 0.0
            self.get_logger().info(
                f"Waiting at waypoint for scan completion. remaining={self.goal_wait_until - now_sec:.1f}s",
                throttle_duration_sec=1.0
            )
        else:
            cmd.angular.z = 0.0
            cmd.linear.x = 0.0
            self.get_logger().info(
                f"Goal reached dist={distance_xy:.2f}m",
                throttle_duration_sec=1.0
            )

        self.reset_progress_tracking()
        return cmd

    # --------------------------------------------------
    # No goal / stale goal behavior
    # --------------------------------------------------

    def compute_no_goal_command(self):
        cmd = Twist()
        now = self.get_clock().now()

        if self.no_goal_since is None:
            self.no_goal_since = now

        no_goal_time = self.seconds_since(self.no_goal_since)

        robot_z = self.current_pose.position.z
        depth_error = self.default_target_depth - robot_z

        if self.enable_no_goal_escape and no_goal_time >= self.no_goal_escape_after:
            if self.no_goal_escape_until is None:
                self.no_goal_escape_until = now.nanoseconds * 1e-9 + self.no_goal_escape_duration
                self.get_logger().warn(
                    f"No goal for {no_goal_time:.1f}s. Starting no-goal escape."
                )

            if now.nanoseconds * 1e-9 < self.no_goal_escape_until:
                cmd.linear.x = self.no_goal_escape_reverse_speed
                cmd.linear.z = self.compute_vertical_speed(depth_error)
                cmd.angular.z = self.no_goal_escape_yaw_rate

                self.get_logger().warn(
                    f"NO-GOAL ESCAPE active: cmd_x={cmd.linear.x:.2f}, "
                    f"cmd_yaw={cmd.angular.z:.2f}",
                    throttle_duration_sec=1.0
                )
                return cmd

            self.no_goal_since = now
            self.no_goal_escape_until = None

        if self.bootstrap_scan_without_goal:
            cmd.linear.x = 0.0
            cmd.linear.z = self.compute_vertical_speed(depth_error)
            cmd.angular.z = self.bootstrap_yaw_rate
            return cmd

        if self.stop_without_goal:
            return cmd

        return cmd

    def compute_bootstrap_scan_command(self):
        cmd = Twist()
        robot_z = self.current_pose.position.z
        depth_error = self.default_target_depth - robot_z

        if self.bootstrap_scan_without_goal:
            cmd.linear.x = 0.0
            cmd.linear.z = self.compute_vertical_speed(depth_error)
            cmd.angular.z = self.bootstrap_yaw_rate

        return cmd

    # --------------------------------------------------
    # Recovery
    # --------------------------------------------------

    def is_recovery_active(self):
        if self.recovery_active_until is None:
            return False

        now_sec = self.get_clock().now().nanoseconds * 1e-9

        if now_sec < self.recovery_active_until:
            return True

        self.recovery_active_until = None
        return False

    def start_recovery(self, reason):
        now_sec = self.get_clock().now().nanoseconds * 1e-9

        if self.last_recovery_time is not None:
            if now_sec - self.last_recovery_time < self.recovery_cooldown:
                return

        self.recovery_active_until = now_sec + self.recovery_duration
        self.last_recovery_time = now_sec
        self.reset_progress_tracking()

        self.get_logger().warn(f"Starting recovery maneuver: {reason}")

    # --------------------------------------------------
    # Stuck detection
    # --------------------------------------------------

    def detect_stuck(self, distance_xy, commanded_forward, abs_yaw_error):
        if not self.enable_stuck_detection:
            return False

        # Do not call the vehicle stuck while it is intentionally not driving forward.
        # This happens during large yaw alignment errors.
        if distance_xy < self.stuck_min_distance:
            self.reset_progress_tracking()
            return False

        if abs(commanded_forward) < self.min_cmd_x_for_stuck:
            self.reset_progress_tracking()
            if self.debug_goal_switching:
                self.get_logger().info(
                    f"stuck skip: cmd_x={commanded_forward:.2f} below threshold, "
                    f"yaw_err={math.degrees(abs_yaw_error):.1f}° dist={distance_xy:.2f}m",
                    throttle_duration_sec=2.0)
            return False

        if abs_yaw_error > self.min_yaw_error_for_stuck_skip:
            self.reset_progress_tracking()
            if self.debug_goal_switching:
                self.get_logger().info(
                    f"stuck skip: yaw alignment active, "
                    f"yaw_err={math.degrees(abs_yaw_error):.1f}° dist={distance_xy:.2f}m",
                    throttle_duration_sec=2.0)
            return False

        now = self.get_clock().now()

        if self.last_progress_check_time is None:
            self.last_progress_check_time = now
            self.last_progress_distance = distance_xy
            return False

        elapsed = self.seconds_since(self.last_progress_check_time)

        if elapsed < self.stuck_check_interval:
            return False

        progress = self.last_progress_distance - distance_xy

        self.last_progress_check_time = now
        self.last_progress_distance = distance_xy

        if progress < self.min_progress_distance:
            self.get_logger().warn(
                f"Potentially stuck: progress={progress:.2f}m in {elapsed:.1f}s, "
                f"dist={distance_xy:.2f}m"
            )
            return True

        return False

    def reset_progress_tracking(self):
        self.last_progress_check_time = None
        self.last_progress_distance = None

    # --------------------------------------------------
    # Obstacle checking
    # --------------------------------------------------

    def check_obstacle_ahead(self, robot_x, robot_y, yaw):
        if not self.enable_local_obstacle_check:
            return False, 0, 0

        if self.map_msg is None or self.map_grid is None:
            return False, 0, 0

        resolution = self.map_msg.info.resolution
        origin_x = self.map_msg.info.origin.position.x
        origin_y = self.map_msg.info.origin.position.y
        width = self.map_msg.info.width
        height = self.map_msg.info.height

        checked_count = 0
        obstacle_count = 0

        step = max(resolution, 0.5)
        forward_steps = int(self.lookahead_distance / step)
        lateral_steps = int((self.safety_width / 2.0) / step)

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        for i in range(1, forward_steps + 1):
            forward = i * step

            for j in range(-lateral_steps, lateral_steps + 1):
                lateral = j * step

                wx = robot_x + forward * cos_yaw - lateral * sin_yaw
                wy = robot_y + forward * sin_yaw + lateral * cos_yaw

                gx, gy = self.world_to_grid(wx, wy, resolution, origin_x, origin_y)

                if not self.grid_in_bounds(gx, gy, width, height):
                    continue

                checked_count += 1
                value = self.map_grid[gy, gx]

                if value >= self.occupied_threshold:
                    obstacle_count += 1
                elif self.treat_unknown_as_obstacle and value < 0:
                    obstacle_count += 1

        obstacle_ahead = obstacle_count >= self.obstacle_cell_trigger_count
        return obstacle_ahead, obstacle_count, checked_count

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------

    def compute_vertical_speed(self, depth_error):
        if abs(depth_error) <= self.depth_tolerance:
            return 0.0

        vertical_speed = self.depth_kp * depth_error
        return self.clamp(vertical_speed, -self.max_vertical_speed, self.max_vertical_speed)

    def goal_is_stale(self):
        if self.last_goal_time is None:
            return True

        return self.seconds_since(self.last_goal_time) > self.goal_timeout

    def seconds_since(self, stamp):
        now = self.get_clock().now()
        return (now - stamp).nanoseconds * 1e-9

    @staticmethod
    def world_to_grid(wx, wy, resolution, origin_x, origin_y):
        gx = int((wx - origin_x) / resolution)
        gy = int((wy - origin_y) / resolution)
        return gx, gy

    @staticmethod
    def grid_in_bounds(gx, gy, width, height):
        return 0 <= gx < width and 0 <= gy < height

    @staticmethod
    def get_yaw_from_pose(pose):
        q = pose.orientation

        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)

        return math.atan2(siny_cosp, cosy_cosp)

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


def main(args=None):
    rclpy.init(args=args)
    node = WaypointController()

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
