# -*- coding: utf-8 -*-
"""M3 task pool: field jobs collected once per turn, dispatched per unit.

Jobs are (priority, x, y, kind); lower priority runs first. Greedy nearest
assignment without reservation keeps every unit busy; duplicate effort on
the same tile (two units watering one plant) is harmless no-op overhead.
"""

from agent import planner
from agent.config import CROPS


def _is_ripe(gs, tile):
    return (tile.get("yield_units", 0) > 0 and
            gs.day - tile["planted_day"] >= CROPS[tile["crop"]]["first_yield_day"])


def collect_jobs(gs):
    """All field jobs this turn: water > harvest > plant."""
    jobs = []
    held_seeds = [c for c, n in gs.seeds.items() if n > 0]
    plant_crop = planner.plant_choice(gs, held_seeds)
    for x, y, t in gs.iter_tiles():
        if isinstance(t, dict) and t.get("kind") == "PLANT":
            if not t.get("watered_today"):
                jobs.append((0, x, y, "WATER"))
            elif _is_ripe(gs, t):
                jobs.append((1, x, y, "HARVEST"))
        elif t is None and plant_crop:
            jobs.append((3, x, y, "PLANT"))
    jobs.sort()
    return jobs


def best_job(gs, pos, jobs, unit_index=0):
    """Nearest job for the unit; ties broken by unit index so units fan
    out instead of stacking on one tile."""
    px, py = pos
    best = None
    best_key = None
    for prio, x, y, kind in jobs:
        dist = abs(x - px) + abs(y - py)
        key = (prio, dist, (x + y + unit_index) % 3)
        if best_key is None or key < best_key:
            best_key = key
            best = (prio, x, y, kind)
    return best
