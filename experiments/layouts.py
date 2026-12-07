"""Seeded random layouts of the demo living room for the evaluation experiments.

The base is the dashboard's demo living room (4 x 4 m: table with the apple on it, crate, toy,
PuppyPi and optionally the drone). Each seed moves the table (and its apple), the crate, the toy,
the PuppyPi start and the drone start. Every condition of an experiment uses the same seed list, so
conditions are compared on identical scenes (paired design).

Constraints (checked, re-drawn until met):
  - furniture/objects >= 0.6 m from the walls and >= 1.2 m apart (centres)
  - each approach pose is 0.65 m from its object, towards the room centre, inside the room and
    >= 0.5 m from every other object
  - the PuppyPi starts 1.2-2.6 m from the apple and the crate (searchable from where it starts,
    small objects are hard to see further away) and >= 0.8 m from every object
  - the drone starts >= 0.8 m from every object and from the PuppyPi

    python3 experiments/layouts.py --seed 3 --drone > world.json
"""
import argparse
import copy
import json
import math
import random

ROOM = 4.0
WALL_MARGIN = 0.6
APPROACH_OFFSET = 0.65
MIN_SEPARATION = 1.2

BASE = {
    "robot": {"id": "puppypi_1", "start": [0.0, 0.0, 0.0]},
    "room": {"size": [ROOM, ROOM], "wall_height": 0.25, "wall_color": [0.75, 0.75, 0.72]},
    "entities": {
        "living_room": {"kind": "room", "description": "a room"},
        "table": {"kind": "surface", "in": "living_room",
                  "shape": {"type": "box", "size": [0.4, 0.6, 0.08], "color": [0.55, 0.35, 0.2]},
                  "description": "a brown box", "position": [1.4, 0.8, 0.04], "approach": [0.75, 0.8, 0]},
        "apple": {"kind": "object", "in": "table", "weight_kg": 0.15,
                  "shape": {"type": "sphere", "radius": 0.05, "color": [0.9, 0.05, 0.05]},
                  "description": "a red ball", "position": [1.4, 0.8, 0.13]},
        "crate": {"kind": "container", "in": "living_room",
                  "shape": {"type": "box", "size": [0.3, 0.3, 0.25], "color": [0.1, 0.2, 0.8]},
                  "description": "a blue box", "position": [-1.2, -1.1, 0.125], "approach": [-0.55, -1.1, 180]},
        "toy": {"kind": "object", "in": "living_room",
                "shape": {"type": "sphere", "radius": 0.05, "color": [0.95, 0.85, 0.1]},
                "description": "a yellow ball", "position": [-1.2, -0.3, 0.05], "approach": [-0.55, -0.3, 180],
                "present_in_sim": True},
    },
}
DRONE = {"id": "drone_1", "start": [1.2, 0.0, 0.13, 0]}
PLACED = ("table", "crate", "toy")


def approach_for(x, y):
    """Approach pose (x, y, yaw_deg) 0.65 m from (x, y) along the axis that points most at the centre."""
    if abs(x) >= abs(y):
        side = -math.copysign(1.0, x)
        return [round(x + side * APPROACH_OFFSET, 3), round(y, 3), 0 if side < 0 else 180]
    side = -math.copysign(1.0, y)
    return [round(x, 3), round(y + side * APPROACH_OFFSET, 3), 90 if side < 0 else -90]


def _inside(x, y, margin):
    half = ROOM / 2 - margin
    return abs(x) <= half and abs(y) <= half


def make_layout(seed, *, drone=False, max_tries=10000):
    rng = random.Random(seed)
    for _ in range(max_tries):
        half = ROOM / 2 - WALL_MARGIN
        spots = {name: (rng.uniform(-half, half), rng.uniform(-half, half)) for name in PLACED}
        names = list(spots)
        if any(math.dist(spots[a], spots[b]) < MIN_SEPARATION for i, a in enumerate(names) for b in names[i + 1:]):
            continue
        approaches = {name: approach_for(*spots[name]) for name in PLACED}
        if any(not _inside(a[0], a[1], 0.3) or
               any(math.dist(a[:2], spots[o]) < 0.5 for o in PLACED if o != name)
               for name, a in approaches.items()):
            continue
        start = (rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5))
        if any(math.dist(start, p) < 0.8 for p in spots.values()):
            continue
        if not all(1.2 <= math.dist(start, spots[t]) <= 2.6 for t in ("table", "crate")):
            continue
        drone_start = None
        if drone:
            drone_start = (rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5))
            if any(math.dist(drone_start, p) < 0.8 for p in list(spots.values()) + [start]):
                continue
        break
    else:
        raise RuntimeError(f"no valid layout for seed {seed}")
    world = copy.deepcopy(BASE)
    ents = world["entities"]
    for name in PLACED:
        x, y = (round(v, 3) for v in spots[name])
        ents[name]["position"][:2] = [x, y]
        ents[name]["approach"] = approaches[name]
    ents["apple"]["position"][:2] = list(ents["table"]["position"][:2])  # the apple stays on the table
    world["robot"]["start"] = [round(start[0], 3), round(start[1], 3), round(rng.uniform(-180, 180), 1)]
    if drone:
        world["drone"] = {**DRONE, "start": [round(drone_start[0], 3), round(drone_start[1], 3), 0.13,
                                              round(rng.uniform(-180, 180), 1)]}
    world["layout"] = {"seed": seed, "generator": "experiments/layouts.py"}
    return world


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--drone", action="store_true")
    args = parser.parse_args()
    print(json.dumps(make_layout(args.seed, drone=args.drone), indent=2))


if __name__ == "__main__":
    main()
