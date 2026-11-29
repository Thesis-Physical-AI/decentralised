from puppy_agent.explorer import Frontier, choose
from puppy_agent.navigation import Pose2D
from puppy_agent.rooms import RoomVotes


def test_votes_come_from_room_names_in_the_scene_text():
    votes = RoomVotes(["kitchen", "living_room"])
    assert votes.add("A kitchen counter with a bowl.", 3.2, 0.5) == ["kitchen"]
    assert votes.add("a sofa in a living room", 3.4, 0.4) == ["living_room"]
    assert votes.add("a blue cube", 3.0, 0.0) == []
    assert votes.add("Kitchenette?", 3.0, 0.0) == []  # whole words only
    assert votes.confidence("kitchen", 3.5, 0.5) == 0.5


def test_confidence_spreads_to_neighbouring_cells_and_is_zero_without_votes():
    votes = RoomVotes(["kitchen"])
    for _ in range(4):
        votes.add("kitchen", -2.5, 0.5)
    assert votes.confidence("kitchen", -2.5, 0.5) == 1.0
    assert votes.confidence("kitchen", -1.5, 0.5) == 1.0  # neighbour: only kitchen votes nearby
    assert votes.confidence("kitchen", 5.0, 5.0) == 0.0


def test_bias_only_reorders_frontiers():
    votes = RoomVotes(["kitchen"])
    for _ in range(3):
        votes.add("a kitchen", -3.0, 0.0)
    near_hall = Frontier([], (1.0, 0.0), 1.0)
    far_kitchen = Frontier([], (-2.0, 0.0), 1.0)  # twice as far, but voted kitchen
    robot = Pose2D(0.0, 0.0, 0.0)
    assert choose([near_hall, far_kitchen], robot) is near_hall
    assert choose([near_hall, far_kitchen], robot, bias=votes.bias("kitchen")) is far_kitchen
    assert votes.bias(None) is None
