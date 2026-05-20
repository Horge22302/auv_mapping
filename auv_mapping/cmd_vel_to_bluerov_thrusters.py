#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def yaw_from_quat(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def angle_wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class CmdVelToBlueROVThrusters(Node):
    def __init__(self):
        super().__init__("cmd_vel_to_bluerov_thrusters")

        self.declare_parameter("namespace", "bluerov2_heavy")
        self.declare_parameter("cmd_vel_topic", "/model/bluerov2_heavy/cmd_vel")
        self.declare_parameter("odom_topic", "/model/bluerov2_heavy/odometry")

        self.declare_parameter("depth_hold", True)
        self.declare_parameter("target_z", -90.0)
        self.declare_parameter("vertical_sign", -1.0)
        self.declare_parameter("surge_sign", 1.0)

        self.declare_parameter("max_horizontal_thrust", 25.0)
        self.declare_parameter("max_vertical_thrust", 35.0)
        self.declare_parameter("max_yaw_thrust", 18.0)

        self.declare_parameter("kp_z", 8.0)
        self.declare_parameter("ki_z", 0.5)
        self.declare_parameter("max_z_integral", 10.0)
        self.declare_parameter("kp_yaw", 18.0)

        self.declare_parameter("deadman_timeout", 0.7)

        self.ns = self.get_parameter("namespace").value
        self.cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        self.odom_topic = self.get_parameter("odom_topic").value

        self.depth_hold = bool(self.get_parameter("depth_hold").value)
        self.target_z = float(self.get_parameter("target_z").value)
        self.vertical_sign = float(self.get_parameter("vertical_sign").value)
        self.surge_sign = float(self.get_parameter("surge_sign").value)

        self.max_h = float(self.get_parameter("max_horizontal_thrust").value)
        self.max_v = float(self.get_parameter("max_vertical_thrust").value)
        self.max_yaw = float(self.get_parameter("max_yaw_thrust").value)

        self.kp_z = float(self.get_parameter("kp_z").value)
        self.ki_z = float(self.get_parameter("ki_z").value)
        self.max_z_integral = float(self.get_parameter("max_z_integral").value)
        self.kp_yaw = float(self.get_parameter("kp_yaw").value)

        self.deadman_timeout = float(self.get_parameter("deadman_timeout").value)

        self.last_cmd = Twist()
        self.last_cmd_time = self.get_clock().now()

        self.current_z = None
        self.current_yaw = None
        self.target_yaw = None

        self.thruster_pubs = []
        for i in range(1, 9):
            topic = f"/model/{self.ns}/joint/thruster{i}_joint/cmd_thrust"
            self.thruster_pubs.append(self.create_publisher(Float64, topic, 10))

        self.create_subscription(Twist, self.cmd_vel_topic, self.cmd_cb, 10)
        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, 10)

        self.timer = self.create_timer(0.05, self.update)
        self.log_timer = self.create_timer(1.0, self.log_status)

        self.last_out = [0.0] * 8
        self.last_z_cmd = 0.0
        self.last_yaw_cmd = 0.0
        self.z_integral = 0.0

        self.get_logger().info("cmd_vel_to_bluerov_thrusters started")
        self.get_logger().info(f"cmd_vel input: {self.cmd_vel_topic}")
        self.get_logger().info(f"odom input:    {self.odom_topic}")
        self.get_logger().info(f"namespace:     {self.ns}")
        self.get_logger().info(f"depth hold:    {self.depth_hold}, target_z={self.target_z}")
        self.get_logger().info("Mixer:")
        self.get_logger().info("  surge x -> [ + - + - ]")
        self.get_logger().info("  sway  y -> [ + + - - ]")
        self.get_logger().info("  yaw hold -> disabled; yaw follows cmd_vel.angular.z")

    def cmd_cb(self, msg):
        self.last_cmd = msg
        self.last_cmd_time = self.get_clock().now()

        if self.current_yaw is not None and abs(msg.angular.z) > 1e-3:
            self.target_yaw = None

    def odom_cb(self, msg):
        self.current_z = msg.pose.pose.position.z
        self.current_yaw = yaw_from_quat(msg.pose.pose.orientation)

        if self.target_yaw is None:
            self.target_yaw = self.current_yaw

    def publish_thrusters(self, values):
        for pub, value in zip(self.thruster_pubs, values):
            msg = Float64()
            msg.data = float(value)
            pub.publish(msg)

    def update(self):
        now = self.get_clock().now()
        age = (now - self.last_cmd_time).nanoseconds * 1e-9

        if age > self.deadman_timeout:
            cmd_x = 0.0
            cmd_y = 0.0
            cmd_yaw_user = 0.0
        else:
            cmd_x = self.surge_sign * float(self.last_cmd.linear.x)
            cmd_y = float(self.last_cmd.linear.y)
            cmd_yaw_user = float(self.last_cmd.angular.z)

        # Interpret cmd_vel linear x/y as normalized commands in [-1, 1]
        # and scale them to actual horizontal thrust.
        surge = clamp(cmd_x, -1.0, 1.0) * self.max_h
        sway = clamp(cmd_y, -1.0, 1.0) * self.max_h

        z_cmd = 0.0
        if self.depth_hold and self.current_z is not None:
            z_error = self.target_z - self.current_z
            # PI controller — integral accumulates steady-state buoyancy bias
            dt = 0.05  # matches the 20 Hz timer period
            self.z_integral += z_error * dt
            self.z_integral = clamp(self.z_integral, -self.max_z_integral, self.max_z_integral)
            z_cmd = clamp(
                self.vertical_sign * (self.kp_z * z_error + self.ki_z * self.z_integral),
                -self.max_v, self.max_v
            )

        # Yaw control:
        # The waypoint_controller is responsible for yaw.
        # This mixer only converts cmd_vel.angular.z into yaw thrust.
        # No internal yaw-hold is generated when angular.z is zero.
        yaw_cmd = 0.0
        if self.current_yaw is not None:
            if abs(cmd_yaw_user) > 1e-3:
                # Interpret cmd_vel angular.z as normalized yaw command in [-1, 1]
                # and scale it to yaw thrust.
                yaw_cmd = -clamp(cmd_yaw_user, -1.0, 1.0) * self.max_yaw
                self.target_yaw = self.current_yaw
            else:
                yaw_cmd = 0.0
                self.target_yaw = self.current_yaw

        # Horizontal BlueROV mixer.
        # Thruster 1-4:
        # surge: + - + -
        # sway:  + + - -
        # yaw:   + - - +
        # Final safety clamp for yaw mixing.
        # Prevent excessive horizontal thruster commands from yaw.
        yaw_cmd = clamp(yaw_cmd, -self.max_yaw, self.max_yaw)

        t1 = surge + sway + yaw_cmd
        t2 = -surge + sway - yaw_cmd
        t3 = surge - sway - yaw_cmd
        t4 = -surge - sway + yaw_cmd
        # AXIS_FIX_SWAP_T2_T3_FOR_BLUEROV_FRONT_AXIS
        t2, t3 = t3, t2

        max_abs_h = max(abs(t1), abs(t2), abs(t3), abs(t4), self.max_h)
        if max_abs_h > self.max_h:
            scale = self.max_h / max_abs_h
            t1 *= scale
            t2 *= scale
            t3 *= scale
            t4 *= scale

        # Vertical thrusters after your current SDF fix:
        # all four same sign worked in the behavior demo.
        t5 = z_cmd
        t6 = z_cmd
        t7 = z_cmd
        t8 = z_cmd

        out = [
            clamp(t1, -self.max_h, self.max_h),
            clamp(t2, -self.max_h, self.max_h),
            clamp(t3, -self.max_h, self.max_h),
            clamp(t4, -self.max_h, self.max_h),
            clamp(t5, -self.max_v, self.max_v),
            clamp(t6, -self.max_v, self.max_v),
            clamp(t7, -self.max_v, self.max_v),
            clamp(t8, -self.max_v, self.max_v),
        ]

        self.last_out = out
        self.last_z_cmd = z_cmd
        self.last_yaw_cmd = yaw_cmd

        self.publish_thrusters(out)

    def log_status(self):
        z_txt = "none" if self.current_z is None else f"{self.current_z:.2f}"
        yaw_txt = "none" if self.current_yaw is None else f"{math.degrees(self.current_yaw):.1f}"
        target_yaw_txt = "none" if self.target_yaw is None else f"{math.degrees(self.target_yaw):.1f}"

        self.get_logger().info(
            f"cmd x={self.last_cmd.linear.x:.2f} y={self.last_cmd.linear.y:.2f} "
            f"yaw_in={self.last_cmd.angular.z:.2f} yaw_hold={self.last_yaw_cmd:.2f} "
            f"z_cmd={self.last_z_cmd:.2f} z={z_txt} yaw={yaw_txt} target_yaw={target_yaw_txt} "
            f"thr={[round(v, 1) for v in self.last_out]}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelToBlueROVThrusters()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.publish_thrusters([0.0] * 8)
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
