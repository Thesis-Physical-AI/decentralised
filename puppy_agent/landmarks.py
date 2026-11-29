"""Level-1 landmarks: where the robot itself has confirmed an entity, in its own map frame.

Recorded from the robot's own evidence only (a VLM-confirmed arrival or sighting plus the robot's own
pose), never from the world file. Kept for the whole session, so later steps and plan revisions drive
straight back with Nav2 instead of searching again; reported to the centre as review-needed
`entity_located` observations.

    arrival  (movetowards/inspect confirmed "arrived"): position = robot pose + ARRIVAL_AHEAD_M ahead
    sighting (search confirmed "visible"):              no position (range unknown), only where it was
                                                        seen from and the heading it was seen at
"""
import math
from dataclasses import asdict, dataclass
from typing import Optional

from .navigation import Pose2D

ARRIVAL_AHEAD_M = 0.5  # a confirmed "arrived" means the target is about this far in front of the robot


@dataclass
class Landmark:
    name: str
    seen_from: tuple  # (x, y, yaw) robot pose in its map frame when confirmed
    position: Optional[tuple]  # (x, y) estimate in the map frame, None for a sighting from afar
    kind: str  # "arrival" or "sighting"
    step_id: str
    plan_revision: int
    t: float

    def to_dict(self):
        out = asdict(self)
        out["seen_from"] = [round(v, 3) for v in self.seen_from]
        out["position"] = [round(v, 3) for v in self.position] if self.position else None
        return out


class Landmarks:
    def __init__(self, frame="map"):
        self.frame = frame
        self._marks = {}

    def __contains__(self, name):
        return name in self._marks

    def get(self, name):
        return self._marks.get(name)

    def all(self):
        return list(self._marks.values())

    def record(self, name, pose, kind, step_id, plan_revision, t):
        position = None
        if kind == "arrival":
            position = (pose.x + ARRIVAL_AHEAD_M * math.cos(pose.yaw), pose.y + ARRIVAL_AHEAD_M * math.sin(pose.yaw))
        previous = self._marks.get(name)
        if previous is not None and previous.kind == "arrival" and kind == "sighting":
            return previous  # a distant sighting never replaces a confirmed arrival
        mark = Landmark(name, (pose.x, pose.y, pose.yaw), position, kind, step_id, plan_revision, t)
        self._marks[name] = mark
        return mark

    def revisit_pose(self, name):
        """Where to drive to see `name` again: the pose it was confirmed from."""
        mark = self._marks.get(name)
        return Pose2D(*mark.seen_from) if mark else None

    def observation_value(self, mark, area=None):
        value = {"frame": self.frame, "seen_from": [round(v, 3) for v in mark.seen_from], "landmark": mark.kind}
        if mark.position:
            value["pose"] = [round(v, 3) for v in mark.position]
        if area:
            value["in"] = area
        return value
