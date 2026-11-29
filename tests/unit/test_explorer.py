import numpy as np
import pytest

from puppy_agent.explorer import Grid, choose, find_frontiers, frontier_mask
from puppy_agent.navigation import Pose2D

U, F, O = -1, 0, 100


def room(width=40, height=20, known_cols=20):
    """A walled room mapped up to column known_cols; everything to the right is still unknown."""
    cells = np.full((height, width), U, dtype=np.int16)
    cells[:, :known_cols] = F
    cells[0, :known_cols] = O
    cells[-1, :known_cols] = O
    cells[:, 0] = O
    return Grid(cells, 0.05, 0.0, 0.0)


def test_frontier_is_free_space_next_to_unknown():
    grid = room()
    mask = frontier_mask(grid.cells)
    assert mask[5, 19] and not mask[5, 18]  # the last known column touches the unknown
    assert not mask[0, 19]  # walls are never frontiers


def test_frontier_cluster_and_goal():
    frontiers = find_frontiers(room())
    assert len(frontiers) == 1
    gx, gy = frontiers[0].goal
    assert gx == pytest.approx(19.5 * 0.05) and gy == pytest.approx(0.5, abs=0.05)
    assert frontiers[0].size_m == pytest.approx(18 * 0.05)


def test_small_gaps_are_not_frontiers():
    grid = room(known_cols=40)
    grid.cells[10, 5] = U  # one unknown cell inside the mapped room (sensor noise)
    assert find_frontiers(grid, min_size_m=0.3) == []


def test_fully_mapped_room_has_nothing_left():
    grid = room(known_cols=40)
    grid.cells[:, -1] = O
    assert choose(find_frontiers(grid), Pose2D(0.5, 0.5, 0.0)) is None


def two_doorways():
    grid = room(width=60, height=40, known_cols=30)
    grid.cells[:, 29] = O  # a wall at the edge of the known area ...
    grid.cells[5:12, 29] = F  # ... with a near doorway (7 cells)
    grid.cells[25:39, 29] = F  # ... and a far, wider one (14 cells)
    return grid


def test_nearest_frontier_first_and_blacklist_skips_failed_goals():
    grid = two_doorways()
    frontiers = find_frontiers(grid)
    assert len(frontiers) == 2
    robot = Pose2D(0.5, 0.4, 0.0)
    near = choose(frontiers, robot, size_weight=0.0)
    assert near.goal[1] < 1.0
    other = choose(frontiers, robot, blacklist=[near.goal], size_weight=0.0)
    assert other is not near and other.goal[1] > 1.0


def test_bias_reorders_but_never_adds_frontiers():
    frontiers = find_frontiers(two_doorways())
    robot = Pose2D(0.5, 0.4, 0.0)
    favour_far = choose(frontiers, robot, bias=lambda x, y: 5.0 if y > 1.0 else 0.0)
    assert favour_far.goal[1] > 1.0
    assert choose([], robot, bias=lambda x, y: 100.0) is None


def test_frontier_under_the_robot_is_skipped():
    frontiers = find_frontiers(room())
    at_frontier = Pose2D(*frontiers[0].goal, 0.0)
    assert choose(frontiers, at_frontier) is None


def test_grid_cell_round_trip_and_areas():
    grid = room()
    assert grid.to_cell(*grid.to_world(7, 3)) == (7, 3)
    assert grid.known_m2() == pytest.approx(20 * 20 * 0.05 ** 2)
    assert 0 < grid.known_free_m2() < grid.known_m2()
