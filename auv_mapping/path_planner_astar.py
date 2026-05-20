#!/usr/bin/env python3
"""
path_planner_astar.py — ROS2 port (ROS1 original → rclpy)
Portierungsänderungen:
  rospy.* → rclpy / self.get_logger() / self.create_* / self.get_clock()
  rospy.Rate-Loop → self.create_timer
  rospy.get_param → declare_parameter / get_parameter
  rospy.Time.now() - t → .nanoseconds * 1e-9
"""
import math
import heapq
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

from nav_msgs.msg import OccupancyGrid, Odometry, Path
from geometry_msgs.msg import PointStamped, PoseStamped
from visualization_msgs.msg import Marker


class AStarPathPlanner(Node):
    def __init__(self):
        super().__init__("path_planner_astar")

        self.declare_parameter("map_topic",                "/map")
        self.declare_parameter("pose_topic",               "/model/bluerov2_heavy/odometry")
        self.declare_parameter("goal_topic",               "/selected_frontier_goal")
        self.declare_parameter("path_topic",               "/planned_path")
        self.declare_parameter("next_waypoint_topic",      "/next_waypoint")
        self.declare_parameter("next_waypoint_marker_topic", "/next_waypoint_marker")
        self.declare_parameter("occupied_threshold",       50)
        self.declare_parameter("treat_unknown_as_obstacle", False)
        self.declare_parameter("obstacle_inflation_cells", 2)
        self.declare_parameter("clear_start_radius_cells", 5)
        self.declare_parameter("plan_rate",                0.3)
        self.declare_parameter("lookahead_distance",       6.0)
        self.declare_parameter("waypoint_stability_dist", 1.0)
        self.declare_parameter("min_path_length",          2)
        self.declare_parameter("max_expanded_cells",       50000)
        self.declare_parameter("goal_timeout",             5.0)
        self.declare_parameter("allow_partial_paths",      False)
        self.declare_parameter("enable_path_pruning",      True)
        self.declare_parameter("pruning_distance_threshold", 0.5)
        self.declare_parameter("pruning_angle_threshold",  10.0)
        self.declare_parameter("enable_path_smoothing",    True)
        self.declare_parameter("smoothing_iterations",     1)
        self.declare_parameter("enable_path_replanning",   True)
        self.declare_parameter("start_search_radius_cells",  8)
        self.declare_parameter("goal_search_radius_cells",   12)

        p = self.get_parameter
        self.map_topic              = p("map_topic").value
        self.pose_topic             = p("pose_topic").value
        self.goal_topic             = p("goal_topic").value
        self.path_topic             = p("path_topic").value
        self.next_waypoint_topic    = p("next_waypoint_topic").value
        self.next_marker_topic      = p("next_waypoint_marker_topic").value
        self.occupied_threshold     = p("occupied_threshold").value
        self.treat_unknown          = p("treat_unknown_as_obstacle").value
        self.inflation_cells        = p("obstacle_inflation_cells").value
        self.clear_start_radius     = int(p("clear_start_radius_cells").value)
        self.plan_rate              = float(p("plan_rate").value)
        self.lookahead_distance     = float(p("lookahead_distance").value)
        self.waypoint_stability_dist = float(p("waypoint_stability_dist").value)
        self.min_path_length        = p("min_path_length").value
        self.max_expanded_cells     = p("max_expanded_cells").value
        self.goal_timeout           = float(p("goal_timeout").value)
        self.allow_partial          = p("allow_partial_paths").value
        self.enable_pruning         = p("enable_path_pruning").value
        self.pruning_dist           = float(p("pruning_distance_threshold").value)
        self.pruning_angle          = float(p("pruning_angle_threshold").value)
        self.enable_smoothing       = p("enable_path_smoothing").value
        self.smoothing_iter         = p("smoothing_iterations").value
        self.enable_replanning      = p("enable_path_replanning").value
        self.start_search_radius    = int(p("start_search_radius_cells").value)
        self.goal_search_radius     = int(p("goal_search_radius_cells").value)

        self.map_msg        = None
        self.map_grid       = None
        self.inflated_blocked = None
        self.current_pose   = None
        self.current_goal   = None
        self.last_goal_time = None
        self.last_published_wp = None   # (wx, wy) — stability filter

        self.path_pub   = self.create_publisher(Path,         self.path_topic,       1)
        self.wp_pub     = self.create_publisher(PointStamped, self.next_waypoint_topic, 1)
        self.marker_pub = self.create_publisher(Marker,       self.next_marker_topic, 1)

        self.create_subscription(OccupancyGrid, self.map_topic,  self.map_cb,  1)
        self.create_subscription(Odometry,      self.pose_topic, self.pose_cb, 10)
        self.create_subscription(PointStamped,  self.goal_topic, self.goal_cb, 10)

        self.create_timer(1.0 / self.plan_rate, self.plan_and_publish)

        self.get_logger().info("A* Path Planner (ROS2) started")
        self.get_logger().info(f"  map:  {self.map_topic}")
        self.get_logger().info(f"  pose: {self.pose_topic}")
        self.get_logger().info(f"  goal: {self.goal_topic}")
        self.get_logger().info(f"  plan_rate={self.plan_rate} Hz  lookahead={self.lookahead_distance} m")

    # ── Callbacks ─────────────────────────────────────────────────────────────
    def map_cb(self, msg):
        self.map_msg = msg
        if msg.info.width == 0 or msg.info.height == 0:
            return
        self.map_grid = np.array(msg.data, dtype=np.int16).reshape(
            (msg.info.height, msg.info.width))
        self.inflated_blocked = self._make_blocked(self.map_grid)

    def pose_cb(self, msg):
        self.current_pose = msg.pose.pose

    def goal_cb(self, msg):
        self.current_goal   = msg
        self.last_goal_time = self.get_clock().now()

    # ── Main planning loop ────────────────────────────────────────────────────
    def plan_and_publish(self):
        if not self.enable_replanning:
            return
        if self.map_msg is None or self.map_grid is None:
            self.get_logger().info("Waiting for map…", throttle_duration_sec=2.0)
            return
        if self.current_pose is None:
            self.get_logger().info("Waiting for pose…", throttle_duration_sec=2.0)
            return
        if self.current_goal is None or self.last_goal_time is None:
            self.get_logger().info("Waiting for goal…", throttle_duration_sec=2.0)
            self._delete_marker(self.map_msg.header.frame_id)
            return

        age = (self.get_clock().now() - self.last_goal_time).nanoseconds * 1e-9
        if age > self.goal_timeout:
            self.get_logger().warn(
                f"Goal stale ({age:.1f}s)", throttle_duration_sec=2.0)
            self._delete_marker(self.map_msg.header.frame_id)
            return

        res   = self.map_msg.info.resolution
        ox    = self.map_msg.info.origin.position.x
        oy    = self.map_msg.info.origin.position.y
        w     = self.map_msg.info.width
        h     = self.map_msg.info.height
        frame = self.map_msg.header.frame_id

        rx, ry = self.current_pose.position.x, self.current_pose.position.y
        gx_w   = self.current_goal.point.x
        gy_w   = self.current_goal.point.y
        gz_w   = self.current_goal.point.z

        start = self._w2g(rx, ry, res, ox, oy)
        goal  = self._w2g(gx_w, gy_w, res, ox, oy)

        # Planning safety:
        # The AUV's own cell and nearby inflated cells must be considered free,
        # otherwise A* can fail with "start in obstacle".
        self._clear_start_area(self.inflated_blocked, start)

        if not self._in_bounds(start[0], start[1], w, h):
            self.get_logger().warn("start outside map", throttle_duration_sec=2.0)
            self._delete_marker(frame)
            return

        if not self._in_bounds(goal[0], goal[1], w, h):
            self.get_logger().warn("goal outside map", throttle_duration_sec=2.0)
            self._delete_marker(frame)
            return

        if self.inflated_blocked[start[1], start[0]]:
            new_start = self._nearest_free(start, self.start_search_radius, w, h)
            if new_start is None:
                self.get_logger().warn("start in obstacle and no nearby free start found", throttle_duration_sec=2.0)
                self._delete_marker(frame)
                return
            self.get_logger().warn(
                f"start in obstacle -> shifted start {start} -> {new_start}",
                throttle_duration_sec=2.0)
            start = new_start

        if self.inflated_blocked[goal[1], goal[0]]:
            new_goal = self._nearest_free(goal, self.goal_search_radius, w, h)
            if new_goal is None:
                self.get_logger().warn("goal in obstacle and no nearby free goal found", throttle_duration_sec=2.0)
                self._delete_marker(frame)
                return
            self.get_logger().warn(
                f"goal in obstacle -> shifted goal {goal} -> {new_goal}",
                throttle_duration_sec=2.0)
            goal = new_goal

        path_cells, complete = self._astar(start, goal, w, h)
        if not path_cells:
            self.get_logger().warn("A*: no path found", throttle_duration_sec=2.0)
            self._delete_marker(frame); return

        raw_len = len(path_cells)
        if self.enable_pruning:
            path_cells = self._prune(path_cells)
        pruned_len = len(path_cells)
        if self.enable_smoothing:
            for _ in range(max(0, int(self.smoothing_iter))):
                path_cells = self._smooth(path_cells)
        final_len = len(path_cells)

        path_world = [self._g2w(gx, gy, res, ox, oy) for gx, gy in path_cells]
        self._publish_path(path_world, gz_w, frame)
        self._publish_waypoint(path_world, gz_w, frame)

        status = "complete" if complete else "partial"
        self.get_logger().info(
            f"A* {status}: raw={raw_len} pruned={pruned_len} final={final_len} "
            f"len={self._path_len(path_world):.2f}m  goal=({gx_w:.2f},{gy_w:.2f})",
            throttle_duration_sec=1.0)

    # ── Grid ──────────────────────────────────────────────────────────────────
    def _clear_start_area(self, blocked, start):
        """
        Clear a small circular area around the current robot grid cell.
        This prevents the A* planner from rejecting the start pose when
        the robot's own sonar returns or inflation mark nearby cells occupied.
        """
        sx, sy = start
        h, w = blocked.shape
        r = int(self.clear_start_radius)

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                x = sx + dx
                y = sy + dy
                if 0 <= x < w and 0 <= y < h:
                    blocked[y, x] = False

    def _make_blocked(self, grid):
        occupied = grid >= self.occupied_threshold
        if self.treat_unknown:
            occupied = np.logical_or(occupied, grid < 0)
        inflated = np.copy(occupied)
        r = int(self.inflation_cells)
        if r <= 0:
            return inflated
        h, w = grid.shape
        for oy, ox in np.argwhere(occupied):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx*dx + dy*dy > r*r: continue
                    nx, ny = ox+dx, oy+dy
                    if 0 <= nx < w and 0 <= ny < h:
                        inflated[ny, nx] = True
        return inflated

    # ── A* ────────────────────────────────────────────────────────────────────
    def _astar(self, start, goal, w, h):
        heap = [(0.0, start)]
        came_from = {}
        g = {start: 0.0}
        closed = set()
        expanded = 0
        best, best_h = start, self._h(start, goal)

        while heap:
            _, cur = heapq.heappop(heap)
            if cur in closed: continue
            closed.add(cur); expanded += 1
            hv = self._h(cur, goal)
            if hv < best_h:
                best_h = hv; best = cur
            if expanded > self.max_expanded_cells:
                self.get_logger().warn(f"A* aborted: >{self.max_expanded_cells} cells")
                if self.allow_partial and best != start:
                    return self._reconstruct(came_from, best), False
                return [], False
            if cur == goal:
                return self._reconstruct(came_from, cur), True
            for nb, cost in self._neighbors(cur):
                nx, ny = nb
                if not self._in_bounds(nx, ny, w, h): continue
                if self.inflated_blocked[ny, nx]: continue
                tg = g[cur] + cost
                if nb not in g or tg < g[nb]:
                    came_from[nb] = cur
                    g[nb] = tg
                    heapq.heappush(heap, (tg + self._h(nb, goal), nb))

        if self.allow_partial and best != start:
            return self._reconstruct(came_from, best), False
        return [], False

    def _nearest_free(self, center, radius, w, h):
        cx, cy = center
        best = None
        best_d2 = None

        for r in range(0, int(radius) + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy > r * r:
                        continue
                    nx, ny = cx + dx, cy + dy
                    if not self._in_bounds(nx, ny, w, h):
                        continue
                    if self.inflated_blocked[ny, nx]:
                        continue
                    d2 = dx * dx + dy * dy
                    if best is None or d2 < best_d2:
                        best = (nx, ny)
                        best_d2 = d2
            if best is not None:
                return best

        return None

    def _neighbors(self, cell):
        x, y = cell
        return [
            ((x+1,y),1.0),((x-1,y),1.0),((x,y+1),1.0),((x,y-1),1.0),
            ((x+1,y+1),math.sqrt(2)),((x-1,y+1),math.sqrt(2)),
            ((x+1,y-1),math.sqrt(2)),((x-1,y-1),math.sqrt(2)),
        ]

    def _h(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    def _reconstruct(self, came_from, cur):
        path = [cur]
        while cur in came_from:
            cur = came_from[cur]; path.append(cur)
        path.reverse(); return path

    # ── Path post-processing ──────────────────────────────────────────────────
    def _prune(self, cells):
        if len(cells) <= 2: return cells
        pruned = [cells[0]]; i = 0
        while i < len(cells)-1:
            best_j = i+1
            for j in range(len(cells)-1, i, -1):
                if self._line_free(cells[i], cells[j]):
                    best_j = j; break
            pruned.append(cells[best_j]); i = best_j
        return pruned

    def _smooth(self, cells):
        if len(cells) <= 2: return cells
        smoothed = [cells[0]]
        for i in range(1, len(cells)-1):
            if not self._line_free(smoothed[-1], cells[i+1]):
                smoothed.append(cells[i])
        smoothed.append(cells[-1]); return smoothed

    def _line_free(self, a, b):
        w = self.map_msg.info.width; h = self.map_msg.info.height
        for gx, gy in self._bresenham(a[0], a[1], b[0], b[1]):
            if not self._in_bounds(gx, gy, w, h): return False
            if self.inflated_blocked[gy, gx]: return False
        return True

    def _bresenham(self, x0, y0, x1, y1):
        cells = []
        dx, dy = abs(x1-x0), abs(y1-y0)
        sx, sy = (1 if x0<x1 else -1), (1 if y0<y1 else -1)
        err = dx-dy; x, y = x0, y0
        while True:
            cells.append((x,y))
            if x==x1 and y==y1: break
            e2 = 2*err
            if e2 > -dy: err -= dy; x += sx
            if e2 <  dx: err += dx; y += sy
        return cells

    # ── Publishers ────────────────────────────────────────────────────────────
    def _publish_path(self, path_world, goal_z, frame):
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame
        for wx, wy in path_world:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = wx
            ps.pose.position.y = wy
            ps.pose.position.z = 0.0  # RViz visualization on OccupancyGrid plane
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def _publish_waypoint(self, path_world, goal_z, frame):
        if len(path_world) < self.min_path_length:
            return
        accumulated = 0.0
        selected = path_world[-1]
        for i in range(1, len(path_world)):
            x0, y0 = path_world[i - 1]
            x1, y1 = path_world[i]
            accumulated += math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
            if accumulated >= self.lookahead_distance:
                selected = path_world[i]
                break

        # Stability filter: suppress publish if waypoint barely moved.
        if self.last_published_wp is not None:
            lx, ly = self.last_published_wp
            if math.sqrt((selected[0] - lx) ** 2 + (selected[1] - ly) ** 2) \
                    < self.waypoint_stability_dist:
                return  # old waypoint still valid — don't thrash downstream

        self.last_published_wp = selected

        wp = PointStamped()
        wp.header.stamp    = self.get_clock().now().to_msg()
        wp.header.frame_id = frame
        wp.point.x = selected[0]
        wp.point.y = selected[1]
        wp.point.z = goal_z
        self.wp_pub.publish(wp)
        self._publish_marker(wp)

    def _publish_marker(self, wp):
        m = Marker()
        m.header = wp.header
        m.ns = "next_waypoint"; m.id = 0
        m.type = Marker.SPHERE; m.action = Marker.ADD
        m.pose.position.x = wp.point.x
        m.pose.position.y = wp.point.y
        m.pose.position.z = 1.2
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 1.2
        m.color.r=0.0; m.color.g=0.2; m.color.b=1.0; m.color.a=1.0
        m.lifetime = Duration(seconds=1.5).to_msg()
        self.marker_pub.publish(m)

    def _delete_marker(self, frame):
        m = Marker()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = frame
        m.ns="next_waypoint"; m.id=0; m.action=Marker.DELETE
        self.marker_pub.publish(m)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _w2g(self, wx, wy, res, ox, oy):
        return int((wx-ox)/res), int((wy-oy)/res)

    def _g2w(self, gx, gy, res, ox, oy):
        return ox+(gx+0.5)*res, oy+(gy+0.5)*res

    def _in_bounds(self, gx, gy, w, h):
        return 0 <= gx < w and 0 <= gy < h

    def _path_len(self, path):
        return sum(math.sqrt((path[i][0]-path[i-1][0])**2+(path[i][1]-path[i-1][1])**2)
                   for i in range(1, len(path)))


def main(args=None):
    rclpy.init(args=args)
    node = AStarPathPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == "__main__":
    main()
