#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid


class LaserScanMapper(Node):
    def __init__(self):
        super().__init__("laserscan_mapper")

        # -----------------------------
        # Parameters
        # -----------------------------
        self.declare_parameter("map_frame", "world")
        self.declare_parameter("pose_topic", "/model/bluerov2_heavy/odometry")
        self.declare_parameter("scan_topic", "/model/bluerov2_heavy/scanning_sonar")
        self.declare_parameter("map_topic", "/map")

        self.declare_parameter("grid_size", 400)
        self.declare_parameter("resolution", 0.5)

        self.declare_parameter("max_mapping_range", 12.0)
        self.declare_parameter("min_valid_hit_range", 0.3)
        self.declare_parameter("beam_step", 1)

        self.declare_parameter("logodds_free", -0.35)
        self.declare_parameter("logodds_occ", 0.85)
        self.declare_parameter("logodds_min", -4.0)
        self.declare_parameter("logodds_max", 4.0)

        self.declare_parameter("free_threshold", -0.4)
        self.declare_parameter("occupied_threshold", 0.7)

        self.declare_parameter("use_inf_as_free", True)
        self.declare_parameter("mark_hits_as_occupied", True)
        self.declare_parameter("ignore_near_hits", False)

        self.map_frame = self.get_parameter("map_frame").value
        self.pose_topic = self.get_parameter("pose_topic").value
        self.scan_topic = self.get_parameter("scan_topic").value
        self.map_topic = self.get_parameter("map_topic").value

        self.grid_size = int(self.get_parameter("grid_size").value)
        self.resolution = float(self.get_parameter("resolution").value)
        self.origin_offset = self.grid_size // 2

        self.max_mapping_range = float(self.get_parameter("max_mapping_range").value)
        self.min_valid_hit_range = float(self.get_parameter("min_valid_hit_range").value)
        self.beam_step = int(self.get_parameter("beam_step").value)

        self.logodds_free = float(self.get_parameter("logodds_free").value)
        self.logodds_occ = float(self.get_parameter("logodds_occ").value)
        self.logodds_min = float(self.get_parameter("logodds_min").value)
        self.logodds_max = float(self.get_parameter("logodds_max").value)

        self.free_threshold = float(self.get_parameter("free_threshold").value)
        self.occupied_threshold = float(self.get_parameter("occupied_threshold").value)

        self.use_inf_as_free = bool(self.get_parameter("use_inf_as_free").value)
        self.mark_hits_as_occupied = bool(self.get_parameter("mark_hits_as_occupied").value)
        self.ignore_near_hits = bool(self.get_parameter("ignore_near_hits").value)

        # -----------------------------
        # State
        # -----------------------------
        self.pose = None

        self.logodds_grid = np.zeros(
            (self.grid_size, self.grid_size),
            dtype=np.float32
        )

        self.output_grid = np.full(
            (self.grid_size, self.grid_size),
            -1,
            dtype=np.int8
        )

        self.map_pub = self.create_publisher(
            OccupancyGrid,
            self.map_topic,
            1
        )

        self.pose_sub = self.create_subscription(
            Odometry,
            self.pose_topic,
            self.pose_callback,
            10
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            self.scan_topic,
            self.scan_callback,
            10
        )

        self.get_logger().info("ROS2 LaserScan Mapper started")
        self.get_logger().info(f"Pose topic: {self.pose_topic}")
        self.get_logger().info(f"Scan topic: {self.scan_topic}")
        self.get_logger().info(f"Map topic:  {self.map_topic}")
        self.get_logger().info(f"Map frame:  {self.map_frame}")
        self.get_logger().info(
            f"Grid: {self.grid_size} x {self.grid_size}, resolution {self.resolution:.2f} m"
        )

    @staticmethod
    def yaw_from_quaternion(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def pose_callback(self, msg: Odometry):
        self.pose = msg.pose.pose

    def world_to_grid(self, x, y):
        gx = int(x / self.resolution) + self.origin_offset
        gy = int(y / self.resolution) + self.origin_offset
        return gx, gy

    def grid_in_bounds(self, gx, gy):
        return 0 <= gx < self.grid_size and 0 <= gy < self.grid_size

    def update_logodds(self, gx, gy, delta):
        if not self.grid_in_bounds(gx, gy):
            return

        self.logodds_grid[gy, gx] += delta
        self.logodds_grid[gy, gx] = np.clip(
            self.logodds_grid[gy, gx],
            self.logodds_min,
            self.logodds_max
        )

    @staticmethod
    def bresenham_cells(x0, y0, x1, y1):
        cells = []

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        err = dx - dy
        x, y = x0, y0

        while True:
            cells.append((x, y))

            if x == x1 and y == y1:
                break

            e2 = 2 * err

            if e2 > -dy:
                err -= dy
                x += sx

            if e2 < dx:
                err += dx
                y += sy

        return cells

    def process_beam(self, robot_x, robot_y, global_angle, sensor_range, hit_detected):
        end_x = robot_x + sensor_range * math.cos(global_angle)
        end_y = robot_y + sensor_range * math.sin(global_angle)

        start_gx, start_gy = self.world_to_grid(robot_x, robot_y)
        end_gx, end_gy = self.world_to_grid(end_x, end_y)

        if not self.grid_in_bounds(start_gx, start_gy):
            return False

        cells = self.bresenham_cells(start_gx, start_gy, end_gx, end_gy)

        if not cells:
            return False

        if hit_detected and len(cells) > 1:
            free_cells = cells[:-1]
            occ_cell = cells[-1]
        else:
            free_cells = cells
            occ_cell = None

        for gx, gy in free_cells:
            self.update_logodds(gx, gy, self.logodds_free)

        if hit_detected and occ_cell is not None:
            gx, gy = occ_cell
            self.update_logodds(gx, gy, self.logodds_occ)

        return True

    def scan_callback(self, msg: LaserScan):
        if self.pose is None:
            return

        robot_x = self.pose.position.x
        robot_y = self.pose.position.y
        yaw = self.yaw_from_quaternion(self.pose.orientation)

        max_range = min(msg.range_max, self.max_mapping_range)

        valid_beams = 0
        occupied_beams = 0
        free_only_beams = 0
        ignored_beams = 0

        for i in range(0, len(msg.ranges), self.beam_step):
            raw_range = msg.ranges[i]

            if raw_range is None or math.isnan(raw_range):
                ignored_beams += 1
                continue

            hit_detected = False
            sensor_range = None

            if math.isinf(raw_range):
                if not self.use_inf_as_free:
                    ignored_beams += 1
                    continue

                sensor_range = max_range
                hit_detected = False
                free_only_beams += 1

            elif raw_range <= 0.0:
                sensor_range = max_range
                hit_detected = False
                free_only_beams += 1

            else:
                if raw_range < msg.range_min:
                    ignored_beams += 1
                    continue

                if self.ignore_near_hits and raw_range < self.min_valid_hit_range:
                    ignored_beams += 1
                    continue

                if raw_range > max_range:
                    sensor_range = max_range
                    hit_detected = False
                    free_only_beams += 1
                else:
                    sensor_range = raw_range
                    hit_detected = self.mark_hits_as_occupied
                    if hit_detected:
                        occupied_beams += 1

            relative_angle = msg.angle_min + i * msg.angle_increment
            global_angle = yaw + relative_angle

            success = self.process_beam(
                robot_x=robot_x,
                robot_y=robot_y,
                global_angle=global_angle,
                sensor_range=sensor_range,
                hit_detected=hit_detected
            )

            if success:
                valid_beams += 1

        self.update_output_grid()
        self.publish_map()

        self.get_logger().info(
            f"Scan processed: valid={valid_beams}, free_only={free_only_beams}, "
            f"occupied={occupied_beams}, ignored={ignored_beams}",
            throttle_duration_sec=1.0
        )

    def update_output_grid(self):
        out = np.full(
            (self.grid_size, self.grid_size),
            -1,
            dtype=np.int8
        )

        out[self.logodds_grid < self.free_threshold] = 0
        out[self.logodds_grid > self.occupied_threshold] = 100

        self.output_grid = out

    def publish_map(self):
        msg = OccupancyGrid()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame

        msg.info.resolution = self.resolution
        msg.info.width = self.grid_size
        msg.info.height = self.grid_size

        msg.info.origin.position.x = -(self.grid_size * self.resolution) / 2.0
        msg.info.origin.position.y = -(self.grid_size * self.resolution) / 2.0
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0

        msg.data = self.output_grid.flatten().tolist()

        self.map_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LaserScanMapper()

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
