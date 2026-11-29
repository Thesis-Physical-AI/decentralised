"""Room voting (decision 26): which room does each part of the robot's own map look like?

Votes come from the live feed's open scene answer ("a kitchen counter with a bowl ..."): when it names
one of the mission's rooms, the robot's current map cell gets a vote. Votes are accumulated over many
frames per cell; the confidence only reorders exploration frontiers toward the room a step is about. It
never ends a step or triggers a replan (a small VLM can be confidently wrong).
"""
import math
import re
from collections import Counter, defaultdict

CELL_M = 1.0
BIAS_M = 1.5  # a frontier in a confidently matching cell counts as this much closer


def room_words(name):
    """'living_room' -> ['living room', 'lounge'?]: the name as words (synonyms could be added here)."""
    return [name.replace("_", " ").lower()]


class RoomVotes:
    def __init__(self, rooms, cell_m=CELL_M):
        self.rooms, self.cell_m = list(rooms), cell_m
        self.votes = defaultdict(Counter)  # cell -> Counter(room)
        self._patterns = {room: [re.compile(r"\b" + re.escape(w) + r"\b") for w in room_words(room)]
                          for room in self.rooms}

    def cell(self, x, y):
        return (math.floor(x / self.cell_m), math.floor(y / self.cell_m))

    def add(self, text, x, y):
        """Count every room named in `text` for the cell at (x, y); returns the rooms voted for."""
        text = (text or "").lower()
        named = [room for room, patterns in self._patterns.items() if any(p.search(text) for p in patterns)]
        for room in named:
            self.votes[self.cell(x, y)][room] += 1
        return named

    def confidence(self, room, x, y):
        """Share of the votes for `room` in the cell at (x, y) and its neighbours (0 with no votes)."""
        cx, cy = self.cell(x, y)
        total = hits = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                counts = self.votes.get((cx + dx, cy + dy))
                if counts:
                    weight = 1.0 if dx == dy == 0 else 0.5
                    total += weight * sum(counts.values())
                    hits += weight * counts[room]
        return hits / total if total else 0.0

    def bias(self, room):
        """explorer.choose bias: frontiers that look like `room` come first (None if no room is wanted)."""
        if room is None:
            return None
        return lambda x, y: BIAS_M * self.confidence(room, x, y)

    def summary(self):
        return {f"{cx},{cy}": dict(counts) for (cx, cy), counts in self.votes.items()}
