import json
from pathlib import Path

from sim.occupancy import FREE, OCCUPIED, rasterize, write_map

ROOT = Path(__file__).resolve().parents[2]


def cell(grid, origin, x, y, resolution=0.05):
    rows = grid.shape[0]
    col = int((x - origin[0]) / resolution)
    row = rows - 1 - int((y - origin[1]) / resolution)
    return grid[row, col]


def world(**room):
    return {"room": {"size": [4.0, 4.0], **room},
            "entities": {"table": {"position": [1.0, 0.5, 0.04], "shape": {"type": "box", "size": [0.4, 0.6, 0.08]}},
                         "ball": {"position": [-1.0, -1.0, 0.05], "shape": {"type": "sphere", "radius": 0.05}},
                         "gone": {"position": [-1.0, 1.0, 0.1], "present_in_sim": False,
                                  "shape": {"type": "box", "size": [0.3, 0.3, 0.2]}},
                         "room": {"kind": "room"}}}


def test_walls_and_boxes_are_occupied_and_floor_is_free():
    grid, origin = rasterize(world())
    assert cell(grid, origin, 0.0, 0.0) == FREE
    assert cell(grid, origin, 0.0, 2.0) == OCCUPIED  # north wall
    assert cell(grid, origin, -2.0, 0.3) == OCCUPIED  # west wall
    assert cell(grid, origin, 1.0, 0.5) == OCCUPIED  # table footprint
    assert cell(grid, origin, 1.0, 0.9) == FREE  # just beyond the table


def test_small_objects_and_absent_boxes_do_not_block():
    grid, origin = rasterize(world())
    assert cell(grid, origin, -1.0, -1.0) == FREE  # sphere
    assert cell(grid, origin, -1.0, 1.0) == FREE  # present_in_sim false


def test_interior_walls_block_except_the_doorway():
    w = world(interior_walls=[{"center": [0.0, 1.25], "size": [0.05, 1.5]},
                              {"center": [0.0, -1.25], "size": [0.05, 1.5]}])
    grid, origin = rasterize(w)
    assert cell(grid, origin, 0.0, 1.2) == OCCUPIED
    assert cell(grid, origin, 0.0, -1.2) == OCCUPIED
    assert cell(grid, origin, 0.0, 0.0) == FREE  # 1 m doorway in the middle


def test_write_map_produces_nav2_files(tmp_path):
    with open(ROOT / "sim/worlds/one_room.json", encoding="utf-8") as f:
        yaml_path = write_map(json.load(f), str(tmp_path / "map"))
    text = Path(yaml_path).read_text()
    assert "image: map.pgm" in text and "resolution: 0.05" in text
    header = (tmp_path / "map.pgm").read_bytes()[:2]
    assert header == b"P5"
