"""Frontier exploration on the robot's own SLAM map: where should the robot go next to see more?

A frontier is known-free space next to unknown space: driving there reveals what lies beyond. This
module only reads the occupancy grid the robot built itself (nav_msgs/OccupancyGrid values: -1 unknown,
0 free ... 100 occupied) and the robot's own pose in that map. It never sees the world file.

    grid = Grid(cells, resolution, origin_x, origin_y)        # cells[row][col], row = y, col = x
    frontiers = find_frontiers(grid)                          # clusters of frontier cells
    goal = choose(frontiers, robot_pose, blacklist, bias)     # the next exploration goal, or None

`bias(x, y) -> float` lets later layers (room voting) reorder frontiers; it never adds or removes one.
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FREE_MAX = 25  # occupancy values <= this count as free
UNKNOWN = -1


@dataclass
class Grid:
    cells: np.ndarray  # int8/int16 (rows, cols)
    resolution: float
    origin_x: float
    origin_y: float

    @classmethod
    def from_msg(cls, msg):
        info = msg.info
        cells = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        return cls(cells, info.resolution, info.origin.position.x, info.origin.position.y)

    def to_world(self, row, col):
        return (self.origin_x + (col + 0.5) * self.resolution, self.origin_y + (row + 0.5) * self.resolution)

    def to_cell(self, x, y):
        return (int(math.floor((y - self.origin_y) / self.resolution)),
                int(math.floor((x - self.origin_x) / self.resolution)))

    def known_free_m2(self):
        free = (self.cells >= 0) & (self.cells <= FREE_MAX)
        return float(free.sum()) * self.resolution ** 2

    def known_m2(self):
        return float((self.cells != UNKNOWN).sum()) * self.resolution ** 2


@dataclass
class Frontier:
    cells: list  # [(row, col)]
    goal: tuple  # (x, y) in the map frame: the frontier cell nearest the cluster's centroid
    size_m: float = 0.0  # approximate length of the frontier
    score: float = field(default=0.0, compare=False)


def frontier_mask(cells):
    """Free cells with at least one 4-connected unknown neighbour."""
    free = (cells >= 0) & (cells <= FREE_MAX)
    unknown = cells == UNKNOWN
    near_unknown = np.zeros_like(unknown)
    near_unknown[1:, :] |= unknown[:-1, :]
    near_unknown[:-1, :] |= unknown[1:, :]
    near_unknown[:, 1:] |= unknown[:, :-1]
    near_unknown[:, :-1] |= unknown[:, 1:]
    return free & near_unknown


def find_frontiers(grid, min_size_m=0.3):
    """8-connected clusters of frontier cells at least min_size_m long."""
    mask = frontier_mask(grid.cells)
    seen = np.zeros_like(mask)
    rows, cols = mask.shape
    frontiers = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        cluster, queue = [], deque([(r0, c0)])
        seen[r0, c0] = True
        while queue:
            r, c = queue.popleft()
            cluster.append((int(r), int(c)))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        queue.append((rr, cc))
        size = len(cluster) * grid.resolution
        if size < min_size_m:
            continue
        mr = sum(r for r, _ in cluster) / len(cluster)
        mc = sum(c for _, c in cluster) / len(cluster)
        r, c = min(cluster, key=lambda rc: (rc[0] - mr) ** 2 + (rc[1] - mc) ** 2)
        frontiers.append(Frontier(cluster, grid.to_world(r, c), size))
    return frontiers


def choose(frontiers, pose, blacklist=(), bias=None, blacklist_radius_m=0.4, min_distance_m=0.3,
           size_weight=0.5):
    """The best frontier to visit next, or None when nothing is left to explore.

    Cost = travel distance - size_weight * frontier length - bias(goal): near, large frontiers first.
    Frontiers whose goal is within blacklist_radius_m of a failed goal, or closer than min_distance_m
    to the robot (nothing new would be seen), are skipped.
    """
    best = None
    for f in frontiers:
        gx, gy = f.goal
        distance = math.hypot(gx - pose.x, gy - pose.y)
        if distance < min_distance_m:
            continue
        if any(math.hypot(gx - bx, gy - by) < blacklist_radius_m for bx, by in blacklist):
            continue
        f.score = distance - size_weight * f.size_m - (bias(gx, gy) if bias else 0.0)
        if best is None or f.score < best.score:
            best = f
    return best
