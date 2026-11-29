"""Occupancy map of a sim world file, for Nav2's map server (--map world mode) and for scoring SLAM maps.

The map frame is the world frame. Occupied: the outer walls, interior walls (room.interior_walls) and
the footprint of every box present in the sim; spheres are small objects the robot looks for, not
obstacles. Unknown cells are not used: the whole arena is known in this mode.

    python3 sim/occupancy.py sim/worlds/one_room.json out/map     # writes out/map.pgm + out/map.yaml
"""
import argparse
import math
import os

import numpy as np

FREE, OCCUPIED = 254, 0
WALL_THICKNESS = 0.05


def obstacles(world):
    """Axis-aligned boxes (cx, cy, sx, sy) that block the robot."""
    room = world.get("room") or {}
    boxes = []
    if room.get("size"):
        sx, sy = room["size"]
        t = WALL_THICKNESS
        boxes += [(0, sy / 2, sx + t, t), (0, -sy / 2, sx + t, t), (sx / 2, 0, t, sy + t), (-sx / 2, 0, t, sy + t)]
    for wall in room.get("interior_walls", []):
        boxes.append((*wall["center"], *wall["size"]))
    for spec in world["entities"].values():
        shape = spec.get("shape")
        if shape and shape["type"] == "box" and spec.get("present_in_sim", True) and "position" in spec:
            boxes.append((spec["position"][0], spec["position"][1], shape["size"][0], shape["size"][1]))
    return boxes


def rasterize(world, resolution=0.05, margin=0.5):
    """(grid, origin): grid[row, col] with row 0 at the top (max y), origin = map (x, y) of the bottom-left cell."""
    room = world.get("room") or {}
    if room.get("size"):
        sx, sy = room["size"]
        x0, y0, x1, y1 = -sx / 2, -sy / 2, sx / 2, sy / 2
    else:
        boxes = obstacles(world)
        xs = [b[0] for b in boxes] or [0.0]
        ys = [b[1] for b in boxes] or [0.0]
        x0, y0, x1, y1 = min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2
    x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
    cols, rows = math.ceil((x1 - x0) / resolution), math.ceil((y1 - y0) / resolution)
    grid = np.full((rows, cols), FREE, dtype=np.uint8)
    for cx, cy, bx, by in obstacles(world):
        c0 = max(0, math.floor((cx - bx / 2 - x0) / resolution))
        c1 = min(cols, math.ceil((cx + bx / 2 - x0) / resolution))
        r0 = max(0, math.floor((cy - by / 2 - y0) / resolution))
        r1 = min(rows, math.ceil((cy + by / 2 - y0) / resolution))
        grid[rows - r1:rows - r0, c0:c1] = OCCUPIED  # flip: image row 0 is the top (max y)
    return grid, (x0, y0)


def write_map(world, stem, resolution=0.05):
    """Write <stem>.pgm and <stem>.yaml (Nav2 map_server format); returns the yaml path."""
    grid, (ox, oy) = rasterize(world, resolution)
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    rows, cols = grid.shape
    with open(stem + ".pgm", "wb") as f:
        f.write(f"P5\n{cols} {rows}\n255\n".encode())
        f.write(grid.tobytes())
    with open(stem + ".yaml", "w", encoding="utf-8") as f:
        f.write(f"image: {os.path.basename(stem)}.pgm\nmode: trinary\nresolution: {resolution}\n"
                f"origin: [{ox:.3f}, {oy:.3f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return stem + ".yaml"


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("world")
    parser.add_argument("stem")
    parser.add_argument("--resolution", type=float, default=0.05)
    a = parser.parse_args()
    with open(a.world, encoding="utf-8") as f:
        print(write_map(json.load(f), a.stem, a.resolution))
