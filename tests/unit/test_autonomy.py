import copy

from puppy_agent.semantic_map import SemanticMap, without_positions

WORLD = {"robot": {"id": "puppypi_1", "start": [1.0, 2.0, 0.0]},
         "room": {"size": [4, 4]},
         "entities": {"lounge": {"kind": "room", "approach": [0, 0, 0]},
                      "table": {"kind": "surface", "in": "lounge", "description": "a brown box",
                                "position": [1.0, 0.5, 0.2], "approach": [0.4, 0.5, 0.0]}}}


def test_autonomous_world_has_no_coordinates():
    original = copy.deepcopy(WORLD)
    blind = without_positions(WORLD)
    assert blind["robot"] == {"id": "puppypi_1"}
    assert blind["entities"]["table"] == {"kind": "surface", "in": "lounge", "description": "a brown box"}
    assert "approach" not in blind["entities"]["lounge"]
    assert WORLD == original  # the simulator's and scorer's copy is untouched


def test_semantic_map_from_the_autonomous_world_cannot_navigate_by_coordinates():
    table = SemanticMap.from_world(without_positions(WORLD)).get("table")
    assert table.position is None and table.approach is None and table.parent == "lounge"


def test_name_only_queries_drop_appearance_hints():
    from puppy_agent.semantic_map import name_phrase, names_only
    assert name_phrase("tomato_soup_can") == "a tomato soup can"
    assert name_phrase("apple") == "an apple"
    assert name_phrase("mug_2") == "a mug"
    named = names_only(WORLD)
    assert named["entities"]["table"]["description"] == "a table"
    assert WORLD["entities"]["table"]["description"] == "a brown box"
    assert SemanticMap.from_world(named).get("table").description == "a table"


def test_primitive_stand_ins_keep_their_appearance_description():
    from puppy_agent.semantic_map import names_only
    world = {"entities": {
        "apple": {"kind": "object", "description": "a red ball", "shape": {"type": "sphere", "radius": 0.05}},
        "banana": {"kind": "object", "description": "banana", "shape": {"type": "asset", "usd": "x.usd"}},
        "kitchen": {"kind": "room", "description": "the kitchen"}}}
    named = names_only(world)["entities"]
    assert named["apple"]["description"] == "a red ball"  # no VLM recognises a red sphere as "an apple"
    assert named["banana"]["description"] == "a banana"
    assert named["kitchen"]["description"] == "a kitchen"
