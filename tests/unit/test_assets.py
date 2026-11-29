from sim.assets import DEFAULT_ASSET_ROOT, asset_url, footprint_box
from sim.occupancy import obstacles


def test_asset_paths_resolve_against_the_asset_root(monkeypatch):
    monkeypatch.delenv("ISAAC_ASSET_ROOT", raising=False)
    assert asset_url("Props/YCB/Axis_Aligned/011_banana.usd") == DEFAULT_ASSET_ROOT + "/Props/YCB/Axis_Aligned/011_banana.usd"
    monkeypatch.setenv("ISAAC_ASSET_ROOT", "/mnt/assets/")
    assert asset_url("Props/x.usd") == "/mnt/assets/Props/x.usd"
    assert asset_url("/abs/model.usd") == "/abs/model.usd"
    assert asset_url("https://host/m.usd") == "https://host/m.usd"


def test_only_floor_assets_with_a_footprint_block_the_robot():
    cabinet = {"position": [1, 2, 0], "shape": {"type": "asset", "usd": "c.usd", "footprint": [0.6, 0.5]}}
    banana = {"position": [1, 2, 0.8], "shape": {"type": "asset", "usd": "b.usd"}}
    gone = {**cabinet, "present_in_sim": False}
    assert footprint_box(cabinet) == (1, 2, 0.6, 0.5)
    assert footprint_box(banana) is None and footprint_box(gone) is None
    world = {"room": {}, "entities": {"cabinet": cabinet, "banana": banana}}
    assert obstacles(world) == [(1, 2, 0.6, 0.5)]
