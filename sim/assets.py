"""Realistic object models for sim worlds (no Isaac imports: also used by tests and the occupancy map).

An entity can use a model from the Isaac Sim asset library instead of a plain box or sphere:

    "banana": {"kind": "object", "in": "counter", "position": [x, y, z_bottom],
               "shape": {"type": "asset", "usd": "Props/YCB/Axis_Aligned/011_banana.usd",
                         "scale": 1.0, "yaw": 30, "footprint": [sx, sy]}}

`position` is where the model rests: its bounding box is centred on (x, y) with its bottom at z.
`usd` is relative to the asset root (ISAAC_ASSET_ROOT, default NVIDIA's public Isaac Sim 6.1 library)
or an absolute path/URL. `footprint` (metres) makes it an obstacle in the oracle occupancy map; leave
it out for small objects that sit on furniture. Isaac Sim caches downloaded models.
"""
import os

DEFAULT_ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac"


def asset_root():
    return os.environ.get("ISAAC_ASSET_ROOT", DEFAULT_ASSET_ROOT).rstrip("/")


def asset_url(usd):
    """Absolute path or URL of a model given relative to the asset root (absolute ones pass through)."""
    if "://" in usd or os.path.isabs(usd):
        return usd
    return f"{asset_root()}/{usd.lstrip('/')}"


def footprint_box(spec):
    """(cx, cy, sx, sy) if this entity blocks the robot in the oracle occupancy map, else None."""
    shape = spec.get("shape") or {}
    if not spec.get("present_in_sim", True) or "position" not in spec:
        return None
    if shape.get("type") == "box":
        return (spec["position"][0], spec["position"][1], shape["size"][0], shape["size"][1])
    if shape.get("type") == "asset" and shape.get("footprint"):
        return (spec["position"][0], spec["position"][1], *shape["footprint"])
    return None
