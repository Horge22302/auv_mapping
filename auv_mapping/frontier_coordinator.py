#!/usr/bin/env python3
"""
frontier_coordinator.py

Selects exploration goals from an OccupancyGrid.

Key design decisions ported from the ROS1 multi_frontier_coordinator:
- min_cluster_size=8  — ignores tiny noise clusters
- candidates_per_cluster=5 — spreads N samples along each frontier so the
  scorer sees diverse candidate positions, not just the centroid
- score = cluster_size_weight * sqrt(size) - distance_weight * dist
- goal stability: suppresses micro-jumps (<3 m) and large jumps (>15 m)
- publishes at 0.5 Hz — slower rate prevents waypoint thrashing
"""

import math
from collections import deque

import numpy as np

import rclpy
from rclpy.node import Node

from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import PointStamped
from visualization_msgs.msg import Marker, MarkerArray


class FrontierCoordinator(Node):
    def __init__(self):
        super().__init__("frontier_coordinator")

        # ── Topics ────────────────────────────────────────────────────────────
        self.declare_parameter("map_topic",    "/map")
        self.declare_parameter("pose_topic",   "/model/bluerov2_heavy/odometry")
        self.declare_parameter("goal_topic",   "/selected_frontier_goal")
        self.declare_parameter("marker_topic", "/frontier_markers")

        # ── General ───────────────────────────────────────────────────────────
        self.declare_parameter("target_z",          -90.0)
        self.declare_parameter("update_rate_hz",     0.5)

        # ── Frontier detection ────────────────────────────────────────────────
        self.declare_parameter("min_frontier_size",  8)       # was 3 — ignore noise
        self.declare_parameter("occupied_threshold", 50)
        self.declare_parameter("free_threshold",     10)
        self.declare_parameter("obstacle_clearance_cells", 5)
        self.declare_parameter("robot_radius_cells",  3)
        self.declare_parameter("reachable_only",      True)

        # ── Distance filters ──────────────────────────────────────────────────
        self.declare_parameter("min_frontier_dist",   5.0)    # was 2.5
        self.declare_parameter("max_frontier_dist",  70.0)    # was 50.0

        # ── Candidate spread ──────────────────────────────────────────────────
        # Sample this many evenly-spread points along each frontier cluster
        # instead of just the centroid.  Gives the scorer diverse positions.
        self.declare_parameter("candidates_per_cluster", 5)

        # ── Scoring ───────────────────────────────────────────────────────────
        self.declare_parameter("cluster_size_weight", 2.0)
        self.declare_parameter("distance_weight",     0.35)

        # ── Goal stability ────────────────────────────────────────────────────
        self.declare_parameter("hold_current_goal",          True)
        self.declare_parameter("goal_hold_timeout",          30.0)
        self.declare_parameter("goal_reached_radius",         1.5)
        # Only switch if the new score is this much better than current goal's score.
        self.declare_parameter("goal_switch_min_improvement", 6.0)
        # Suppress goals that jump more than this distance in one update.
        self.declare_parameter("max_goal_jump",              15.0)
        # Suppress goals that are closer than this to the current goal (micro-jumps).
        self.declare_parameter("goal_stability_distance",     3.0)

        # ── Debug ─────────────────────────────────────────────────────────────
        self.declare_parameter("debug_goal_selection",    False)
        self.declare_parameter("goal_jump_warn_distance",  8.0)

        p = self.get_parameter
        self.map_topic    = p("map_topic").value
        self.pose_topic   = p("pose_topic").value
        self.goal_topic   = p("goal_topic").value
        self.marker_topic = p("marker_topic").value

        self.target_z  = float(p("target_z").value)
        self.rate_hz   = float(p("update_rate_hz").value)

        self.min_fron_sz = int(p("min_frontier_size").value)
        self.occ_th      = int(p("occupied_threshold").value)
        self.free_th     = int(p("free_threshold").value)
        self.clearance_cells    = int(p("obstacle_clearance_cells").value)
        self.robot_radius_cells = int(p("robot_radius_cells").value)
        self.reachable_only     = bool(p("reachable_only").value)

        self.min_dist = float(p("min_frontier_dist").value)
        self.max_dist = float(p("max_frontier_dist").value)

        self.candidates_per_cluster = int(p("candidates_per_cluster").value)

        self.cluster_size_weight = float(p("cluster_size_weight").value)
        self.dist_weight         = float(p("distance_weight").value)

        self.hold_current_goal        = bool(p("hold_current_goal").value)
        self.goal_hold_timeout        = float(p("goal_hold_timeout").value)
        self.goal_reached_radius      = float(p("goal_reached_radius").value)
        self.goal_switch_min_improvement = float(p("goal_switch_min_improvement").value)
        self.max_goal_jump            = float(p("max_goal_jump").value)
        self.goal_stability_distance  = float(p("goal_stability_distance").value)

        self.debug_goal_selection   = bool(p("debug_goal_selection").value)
        self.goal_jump_warn_distance = float(p("goal_jump_warn_distance").value)

        # ── State ─────────────────────────────────────────────────────────────
        self.map_msg = None
        self.grid    = None
        self.pose    = None

        self.current_goal       = None   # (wx, wy, sz, score)
        self.current_goal_stamp = None
        self.last_published_goal_xy = None

        # ── Publishers / Subscribers ──────────────────────────────────────────
        self.goal_pub   = self.create_publisher(PointStamped, self.goal_topic,   1)
        self.marker_pub = self.create_publisher(MarkerArray,  self.marker_topic, 1)

        self.create_subscription(OccupancyGrid, self.map_topic,  self.map_cb,  1)
        self.create_subscription(Odometry,      self.pose_topic, self.pose_cb, 10)

        self.create_timer(1.0 / max(self.rate_hz, 0.1), self.update)

        self.get_logger().info("FrontierCoordinator started")
        self.get_logger().info(f"  map:    {self.map_topic}")
        self.get_logger().info(f"  pose:   {self.pose_topic}")
        self.get_logger().info(f"  goal:   {self.goal_topic}  target_z={self.target_z}m")
        self.get_logger().info(
            f"  min_size={self.min_fron_sz}  candidates/cluster={self.candidates_per_cluster}"
            f"  dist=[{self.min_dist},{self.max_dist}]m"
        )
        self.get_logger().info(
            f"  jump_max={self.max_goal_jump}m  stability={self.goal_stability_distance}m"
            f"  reachable={self.reachable_only}"
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def map_cb(self, msg):
        self.map_msg = msg
        if msg.info.width == 0 or msg.info.height == 0:
            self.grid = None
            return
        self.grid = np.array(msg.data, dtype=np.int16).reshape(
            (msg.info.height, msg.info.width)
        )

    def pose_cb(self, msg):
        self.pose = msg.pose.pose

    # ── Main update ───────────────────────────────────────────────────────────

    def update(self):
        if self.map_msg is None or self.grid is None:
            self.get_logger().info("Waiting for map…", throttle_duration_sec=2.0)
            return
        if self.pose is None:
            self.get_logger().info("Waiting for pose…", throttle_duration_sec=2.0)
            return

        frontiers = self._find_frontiers()
        if not frontiers:
            self.get_logger().info("No valid reachable frontiers found",
                                   throttle_duration_sec=2.0)
            self._publish_markers([], None)
            return

        best = self._select_best(frontiers)
        if best is None:
            self.get_logger().info("No frontier passed distance/score filters",
                                   throttle_duration_sec=2.0)
            self._publish_markers(frontiers, None)
            return

        selected = self._apply_goal_stability(frontiers, best)

        self.current_goal       = selected
        self.current_goal_stamp = self.get_clock().now()

        wx, wy, sz, score = selected

        if self.debug_goal_selection:
            if self.last_published_goal_xy is None:
                self.get_logger().info(
                    f"Goal: first=({wx:.2f},{wy:.2f}) frontiers={len(frontiers)}")
            else:
                lx, ly = self.last_published_goal_xy
                jump = math.hypot(wx - lx, wy - ly)
                if jump > self.goal_jump_warn_distance:
                    self.get_logger().warn(
                        f"Goal JUMP {jump:.2f}m  old=({lx:.2f},{ly:.2f})"
                        f" new=({wx:.2f},{wy:.2f}) frontiers={len(frontiers)}")
                else:
                    self.get_logger().info(
                        f"Goal update jump={jump:.2f}m  goal=({wx:.2f},{wy:.2f})"
                        f" frontiers={len(frontiers)}",
                        throttle_duration_sec=2.0)
            self.last_published_goal_xy = (wx, wy)

        goal = PointStamped()
        goal.header.stamp    = self.get_clock().now().to_msg()
        goal.header.frame_id = self.map_msg.header.frame_id
        goal.point.x = wx
        goal.point.y = wy
        goal.point.z = self.target_z
        self.goal_pub.publish(goal)

        self._publish_markers(frontiers, selected)

        self.get_logger().info(
            f"Frontier goal: ({wx:.2f},{wy:.2f})  "
            f"n_frontiers={len(frontiers)} sz={sz} score={score:.2f}",
            throttle_duration_sec=1.0
        )

    # ── Goal stability / jump filter ──────────────────────────────────────────

    def _apply_goal_stability(self, frontiers, best):
        """
        Suppress goal thrashing.

        Rules (in priority order):
        1. No current goal → accept best immediately.
        2. Current goal reached or timed out → accept best.
        3. Current goal no longer near any frontier → accept best.
        4. Best is dramatically better (improvement > threshold) → accept best.
        5. Best jumps more than max_goal_jump from current → keep current.
        6. Best is closer than goal_stability_distance to current → keep current.
        7. Otherwise → accept best.
        """
        if self.current_goal is None or not self.hold_current_goal:
            return best

        cx, cy, csz, cscore = self.current_goal
        rx = self.pose.position.x
        ry = self.pose.position.y

        # Rule 2a: reached
        if math.hypot(cx - rx, cy - ry) <= self.goal_reached_radius:
            return best

        # Rule 2b: timed out
        if self.current_goal_stamp is not None:
            age = (self.get_clock().now() - self.current_goal_stamp).nanoseconds * 1e-9
            if age > self.goal_hold_timeout:
                return best

        # Rule 3: find nearest frontier to current goal
        nearest = None
        nearest_d = 1e18
        for f in frontiers:
            d = math.hypot(f[0] - cx, f[1] - cy)
            if d < nearest_d:
                nearest_d = d
                nearest = f
        if nearest is None or nearest_d > 2.0:
            return best  # current goal evaporated

        bx, by, _, bscore = best
        jump = math.hypot(bx - cx, by - cy)
        improvement = bscore - cscore

        # Rule 4: clearly better frontier → switch
        if improvement > self.goal_switch_min_improvement:
            return best

        # Rule 5: suspiciously large jump → keep current (updated to nearest frontier)
        if jump > self.max_goal_jump:
            self.get_logger().warn(
                f"Goal jump {jump:.1f}m suppressed (max={self.max_goal_jump:.1f}m)",
                throttle_duration_sec=2.0)
            nx, ny, nsz, _ = nearest
            return (nx, ny, nsz, cscore)

        # Rule 6: micro-jump → keep current (updated to nearest frontier)
        if jump < self.goal_stability_distance:
            nx, ny, nsz, _ = nearest
            return (nx, ny, nsz, cscore)

        # Rule 7: reasonable update
        return best

    # ── Frontier detection ────────────────────────────────────────────────────

    def _find_frontiers(self):
        grid = self.grid
        h, w = grid.shape

        free     = (grid >= 0) & (grid <= self.free_th)
        unknown  = grid < 0
        occupied = grid >= self.occ_th

        blocked = self._inflate_mask(occupied, self.clearance_cells)

        reachable = None
        if self.reachable_only:
            reachable = self._reachable_free_mask(free, blocked)
            if reachable is None:
                self.get_logger().warn("Robot not in known free space",
                                       throttle_duration_sec=2.0)
                return []

        # Frontier cell = free cell adjacent to an unknown cell.
        frontier_mask = np.zeros((h, w), dtype=bool)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            shifted = np.zeros((h, w), dtype=bool)
            y0s = max(0, -dy);  y1s = min(h, h - dy)
            x0s = max(0, -dx);  x1s = min(w, w - dx)
            y0d = max(0,  dy);  y1d = min(h, h + dy)
            x0d = max(0,  dx);  x1d = min(w, w + dx)
            shifted[y0d:y1d, x0d:x1d] = unknown[y0s:y1s, x0s:x1s]
            frontier_mask |= free & shifted

        frontier_mask &= ~blocked
        if reachable is not None:
            frontier_mask &= reachable

        clusters  = self._cluster_frontiers(frontier_mask)
        frontiers = []

        for cluster in clusters:
            if len(cluster) < self.min_fron_sz:
                continue

            candidates = self._sample_cluster_candidates(cluster, free, blocked)
            for gx, gy in candidates:
                wx, wy = self._g2w(gx, gy)
                frontiers.append((wx, wy, len(cluster), 0.0))

        return frontiers

    def _sample_cluster_candidates(self, cluster, free, blocked):
        """
        Return up to candidates_per_cluster cells spread along the frontier.
        Sorts by angle from centroid then samples evenly, so candidates are
        geographically spread rather than bunched at the centroid.
        """
        h = free.shape[0]
        w = free.shape[1]

        if not cluster:
            return []

        cx = float(np.mean([c[0] for c in cluster]))
        cy = float(np.mean([c[1] for c in cluster]))

        # Sort by angle from centroid for geographic diversity.
        sorted_cells = sorted(cluster,
                              key=lambda c: math.atan2(c[1] - cy, c[0] - cx))

        n = self.candidates_per_cluster
        if len(sorted_cells) <= n:
            sampled = sorted_cells
        else:
            step = len(sorted_cells) / n
            sampled = [sorted_cells[int(i * step)] for i in range(n)]

        # Filter to safe cells; for each unsafe sample find nearest safe neighbour.
        result = []
        for gx, gy in sampled:
            if self._in_bounds(gx, gy, w, h) and free[gy, gx] and not blocked[gy, gx]:
                result.append((gx, gy))
            else:
                # Try to find nearby safe cell from cluster.
                safe = self._nearest_safe_cluster_cell_near(
                    gx, gy, cluster, free, blocked, w, h)
                if safe is not None:
                    result.append(safe)

        # Deduplicate (rare but possible after snapping).
        seen = set()
        unique = []
        for cell in result:
            if cell not in seen:
                seen.add(cell)
                unique.append(cell)

        return unique if unique else [self._nearest_safe_cluster_cell(cluster, free, blocked)]

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _select_best(self, frontiers):
        if self.pose is None:
            return None

        rx = self.pose.position.x
        ry = self.pose.position.y

        best       = None
        best_score = -1e18

        for wx, wy, sz, _ in frontiers:
            dist = math.hypot(wx - rx, wy - ry)
            if dist < self.min_dist or dist > self.max_dist:
                continue

            score = (self.cluster_size_weight * math.sqrt(float(sz))
                     - self.dist_weight * dist)

            if score > best_score:
                best_score = score
                best = (wx, wy, sz, score)

        return best

    # ── Reachability ──────────────────────────────────────────────────────────

    def _reachable_free_mask(self, free, blocked):
        h, w = free.shape
        rx = self.pose.position.x
        ry = self.pose.position.y

        start = self._w2g(rx, ry)
        if not self._in_bounds(start[0], start[1], w, h):
            return None

        sx, sy = start
        if blocked[sy, sx] or not free[sy, sx]:
            found = self._nearest_free_cell(sx, sy, free, blocked, max_radius=12)
            if found is None:
                return None
            sx, sy = found

        reachable = np.zeros((h, w), dtype=bool)
        q = deque()
        q.append((sx, sy))
        reachable[sy, sx] = True

        while q:
            x, y = q.popleft()
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nx, ny = x + dx, y + dy
                if not self._in_bounds(nx, ny, w, h):
                    continue
                if reachable[ny, nx] or blocked[ny, nx] or not free[ny, nx]:
                    continue
                reachable[ny, nx] = True
                q.append((nx, ny))

        return reachable

    def _nearest_free_cell(self, sx, sy, free, blocked, max_radius=10):
        h, w = free.shape
        for r in range(1, max_radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    nx, ny = sx + dx, sy + dy
                    if not self._in_bounds(nx, ny, w, h):
                        continue
                    if free[ny, nx] and not blocked[ny, nx]:
                        return nx, ny
        return None

    # ── Grid helpers ──────────────────────────────────────────────────────────

    def _inflate_mask(self, mask, radius):
        radius = int(radius)
        if radius <= 0:
            return np.copy(mask)

        h, w     = mask.shape
        inflated = np.copy(mask)
        ys, xs   = np.where(mask)

        for y, x in zip(ys, xs):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dx * dx + dy * dy > radius * radius:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        inflated[ny, nx] = True

        return inflated

    def _cluster_frontiers(self, frontier_mask):
        h, w     = frontier_mask.shape
        visited  = np.zeros((h, w), dtype=bool)
        clusters = []

        for sy in range(h):
            for sx in range(w):
                if not frontier_mask[sy, sx] or visited[sy, sx]:
                    continue

                q       = deque([(sx, sy)])
                visited[sy, sx] = True
                cluster = []

                while q:
                    x, y = q.popleft()
                    cluster.append((x, y))
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                                   (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                        nx, ny = x + dx, y + dy
                        if not self._in_bounds(nx, ny, w, h):
                            continue
                        if visited[ny, nx] or not frontier_mask[ny, nx]:
                            continue
                        visited[ny, nx] = True
                        q.append((nx, ny))

                clusters.append(cluster)

        return clusters

    def _nearest_safe_cluster_cell(self, cluster, free, blocked):
        """Return the cluster cell closest to the cluster centroid that is safe."""
        w = free.shape[1]
        h = free.shape[0]
        cx = float(np.mean([c[0] for c in cluster]))
        cy = float(np.mean([c[1] for c in cluster]))

        best       = cluster[0]
        best_score = -1e18

        for gx, gy in cluster:
            if not self._in_bounds(gx, gy, w, h):
                continue
            if not free[gy, gx] or blocked[gy, gx]:
                continue
            score = -math.hypot(gx - cx, gy - cy)
            if score > best_score:
                best_score = score
                best = (gx, gy)

        return best

    def _nearest_safe_cluster_cell_near(self, gx, gy, cluster, free, blocked, w, h):
        """Among cluster cells, return the one nearest to (gx, gy) that is safe."""
        best   = None
        best_d = 1e18
        for cx, cy in cluster:
            if not self._in_bounds(cx, cy, w, h):
                continue
            if not free[cy, cx] or blocked[cy, cx]:
                continue
            d = math.hypot(cx - gx, cy - gy)
            if d < best_d:
                best_d = d
                best   = (cx, cy)
        return best

    # ── Markers ───────────────────────────────────────────────────────────────

    def _publish_markers(self, frontiers, best):
        arr = MarkerArray()

        delete = Marker()
        delete.header.stamp    = self.get_clock().now().to_msg()
        delete.header.frame_id = self.map_msg.header.frame_id
        delete.ns     = "frontiers"
        delete.id     = 0
        delete.action = Marker.DELETEALL
        arr.markers.append(delete)

        for i, (wx, wy, *_) in enumerate(frontiers[:200]):
            m = Marker()
            m.header.stamp    = self.get_clock().now().to_msg()
            m.header.frame_id = self.map_msg.header.frame_id
            m.ns     = "frontiers"
            m.id     = i + 1
            m.type   = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = wx
            m.pose.position.y = wy
            m.pose.position.z = 1.0
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.45

            if best is not None and math.hypot(wx - best[0], wy - best[1]) < 0.75:
                m.color.r = 0.0; m.color.g = 0.2; m.color.b = 1.0; m.color.a = 1.0
                m.scale.x = m.scale.y = m.scale.z = 1.0
            else:
                m.color.r = 1.0; m.color.g = 0.45; m.color.b = 0.0; m.color.a = 1.0

            arr.markers.append(m)

        self.marker_pub.publish(arr)

    # ── Coordinate conversions ────────────────────────────────────────────────

    def _w2g(self, wx, wy):
        res = self.map_msg.info.resolution
        ox  = self.map_msg.info.origin.position.x
        oy  = self.map_msg.info.origin.position.y
        return int((wx - ox) / res), int((wy - oy) / res)

    def _g2w(self, gx, gy):
        res = self.map_msg.info.resolution
        ox  = self.map_msg.info.origin.position.x
        oy  = self.map_msg.info.origin.position.y
        return ox + (gx + 0.5) * res, oy + (gy + 0.5) * res

    def _in_bounds(self, gx, gy, w, h):
        return 0 <= gx < w and 0 <= gy < h


def main(args=None):
    rclpy.init(args=args)
    node = FrontierCoordinator()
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
