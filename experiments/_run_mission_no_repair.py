#!/usr/bin/env python3
"""E4 baseline: reasoning-layer/run_mission.py with the planner's safety layers switched off.

No local constraint-key check and no repair attempt (max_attempts=1). Everything else (prompting,
Structured Mission Interface, orchestrator) is unchanged. Used only by experiments/planner_eval.py.
"""
import sys
from pathlib import Path

CENTRAL = Path(__file__).resolve().parents[2] / "centralized"
sys.path[:0] = [str(CENTRAL / "reasoning-layer"), str(CENTRAL)]
import reasoning.pipeline_cli as cli  # noqa: E402
import reasoning.planner as planner  # noqa: E402

planner.unknown_constraint_fields = lambda tasks: []


class SingleAttemptPlanner(planner.MissionPlanner):
    def __init__(self, provider, *, max_attempts=1):
        super().__init__(provider, max_attempts=1)


cli.MissionPlanner = SingleAttemptPlanner

if __name__ == "__main__":
    raise SystemExit(cli.main())
