"""Geometry preflight: don't mistake an unreachable fixture for a SLAM failure."""
from collections import deque
import json
from pathlib import Path

import numpy as np

from sim.occupancy import FREE, OCCUPIED, rasterize

ROOT = Path(__file__).resolve().parents[2]


def lab():
    return json.loads((ROOT / "sim/worlds/obstacle_lab.json").read_text())


def free_with_clearance(world, radius=0.25, resolution=0.05):
    grid, origin = rasterize(world, resolution)
    blocked = grid == OCCUPIED
    padded = np.pad(blocked, 6, constant_values=True)
    expanded = blocked.copy()
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            if (dx*resolution)**2+(dy*resolution)**2 <= radius**2+1e-8:
                expanded |= padded[6+dy:6+dy+grid.shape[0], 6+dx:6+dx+grid.shape[1]]

    def cell(x, y):
        return grid.shape[0]-1-int((y-origin[1])/resolution), int((x-origin[0])/resolution)

    return ~expanded, cell


def reachable(free, start):
    found = {start}
    queue = deque(found)
    while queue:
        row, col = queue.popleft()
        for r, c in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
            if 0 <= r < free.shape[0] and 0 <= c < free.shape[1] and free[r,c] and (r,c) not in found:
                found.add((r,c))
                queue.append((r,c))
    return found


def test_all_room_and_object_approaches_are_reachable_with_25cm_clearance():
    world = lab()
    free, cell = free_with_clearance(world)
    start = cell(*world["robot"]["start"][:2])
    assert free[start]
    connected = reachable(free,start)
    for name, spec in world["entities"].items():
        if spec.get("approach") and spec.get("present_in_sim",True):
            assert cell(*spec["approach"][:2]) in connected, name


def test_two_routes_connect_each_partition_even_with_robot_clearance():
    world = lab()
    free, cell = free_with_clearance(world)
    for x in (-2,2):
        assert not free[cell(x,0)]
        for y in (-1.6,1.6):
            assert all(free[cell(x+dx,y)] for dx in (-0.35,0,0.35))


def test_blocking_one_doorway_does_not_disconnect_any_room():
    world = lab()
    world["room"]["interior_walls"].append({"center":[-2,-1.6],"size":[0.12,1.2]})
    free, cell = free_with_clearance(world)
    connected = reachable(free,cell(*world["robot"]["start"][:2]))
    assert cell(0,0) in connected and cell(4,0) in connected


def test_recovery_target_is_absent_but_real_targets_remain_present():
    world = lab()
    assert world["entities"]["teapot"]["present_in_sim"] is False
    assert world["entities"]["teapot"].get("approach") is None
    for name in ("banana","mug","mustard_bottle"):
        assert world["entities"][name].get("present_in_sim",True)
        assert world["entities"][name]["shape"]["type"] == "asset"


def test_fixed_validation_scenarios_use_real_entities_and_preserve_order():
    world = lab()
    for name in ("smoke","route","missing"):
        plan = json.loads((ROOT/f"missions/dispatch_obstacle_lab_{name}.json").read_text())
        for i,step in enumerate(plan["steps"]):
            assert all(value in world["entities"] for value in step["args"].values())
            assert step["depends_on"] == ([f"S{i}"] if i else [])
