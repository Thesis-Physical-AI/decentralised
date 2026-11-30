"""Semantic map: world entity name -> where it is and how to approach it.

Loaded from the "entities" section of a world file (sim/worlds/*.json). The executor uses it to
turn symbolic step arguments (e.g. movetowards{target: "table"}) into navigation goals, the way a
Nav2-based stack turns them into NavigateToPose goals in the map frame.
"""
import json
import math
from dataclasses import dataclass
from typing import Optional

from .navigation import Pose2D


@dataclass
class Entity:
    name: str
    kind: str  # object | container | door | surface | room (same kinds as the centralized world)
    description: str  # phrase for perception, e.g. "a red apple"
    position: Optional[tuple] = None  # (x, y, z) map frame; None for rooms
    approach: Optional[Pose2D] = None  # where to stand to reach or see it
    parent: Optional[str] = None


class SemanticMap:
    def __init__(self, entities):
        self.entities = {entity.name: entity for entity in entities}

    @classmethod
    def from_world(cls, world):
        entities = []
        for name, spec in world["entities"].items():
            approach = spec.get("approach")
            entities.append(Entity(
                name=name, kind=spec["kind"], description=spec.get("description", name.replace("_", " ")),
                position=tuple(spec["position"]) if "position" in spec else None,
                approach=Pose2D(approach[0], approach[1], math.radians(approach[2])) if approach else None,
                parent=spec.get("in")))
        return cls(entities)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_world(json.load(f))

    def get(self, name):
        return self.entities.get(name)


def without_positions(world):
    """The world as an autonomous robot may know it: names, kinds, descriptions and containment only.

    Drops every entity position and approach pose and the robot's start pose, so nothing in the agent can
    navigate by simulator coordinates (autonomous SLAM mode). The simulator and the scorer keep the full world.
    """
    blind = {key: value for key, value in world.items() if key not in ("entities", "robot")}
    blind["robot"] = {key: value for key, value in world.get("robot", {}).items() if key != "start"}
    blind["entities"] = {name: {key: value for key, value in spec.items() if key not in ("position", "approach")}
                         for name, spec in world["entities"].items()}
    return blind


def name_phrase(name):
    """'tomato_soup_can' -> 'a tomato soup can', 'apple' -> 'an apple': what a person would call it."""
    words = name.replace("_", " ").replace("-", " ").strip()
    words = " ".join(w for w in words.split() if not w.isdigit())  # drop instance numbers (mug_2)
    return ("an " if words[:1].lower() in "aeiou" else "a ") + words


def is_primitive(spec):
    """A simulated stand-in (sphere, box, ...) rather than a realistic model: its name says nothing about
    how it looks, so a VLM cannot recognise it by name."""
    shape = spec.get("shape")
    return isinstance(shape, dict) and shape.get("type") not in (None, "asset")


def names_only(world):
    """The world with descriptions replaced by entity names: the robot is asked about "a banana", not the
    scene's appearance hint. Primitive stand-ins (the demo's "apple" is a red sphere) keep their appearance
    description, since no model could recognise a red sphere as "an apple"."""
    out = dict(world)
    out["entities"] = {name: spec if is_primitive(spec) and spec.get("description")
                       else {**spec, "description": name_phrase(name)}
                       for name, spec in world["entities"].items()}
    return out
