# -*- coding: utf-8 -*-
"""Strategy pool for simulator experiments (m2-strategy-search branch).

Each strategy is a plain ``agent(obs)`` factory so experiments.py can pit
any pair against each other in the official simulator. All strategies here
share the M1 "plant -> water -> harvest -> sell" skeleton but differ in the
parameters that matter economically (crop choice, sell cap, ...). Richer
styles (expansion / animals / market timing) join the pool as the M2+
modules land.

Design rule: strategies must be stateless across games (no module-level
memory), never raise, and only communicate through GameState.
"""

from agent import animals, market, planner, route, tasks
from agent.config import BASE_PRICES, CROPS, DEFAULT_SELL_CAP, SHED_ACCESS_TILES
from agent.state import parse


def _step_toward(pos, target):
    """One grid step from pos toward target (Manhattan)."""
    fx, fy = pos
    tx, ty = target
    if fx > tx:
        return "WEST"
    if fx < tx:
        return "EAST"
    if fy > ty:
        return "NORTH"
    if fy < ty:
        return "SOUTH"
    return None


def _is_ripe(gs, tile):
    """Yield available and crop old enough (first_yield_day gate)."""
    return (tile.get("yield_units", 0) > 0 and
            gs.day - tile["planted_day"] >= CROPS[tile["crop"]]["first_yield_day"])


def _farmer_action(gs, crop):
    """Single-crop loop: plant -> water -> harvest, else walk to target."""
    fx, fy = gs.farmer_pos
    tile = gs.tile_at(fx, fy)

    if tile is None and gs.seeds.get(crop, 0) > 0:
        return ["PLANT", crop]

    if isinstance(tile, dict) and tile.get("kind") == "PLANT":
        if _is_ripe(gs, tile):
            return ["HARVEST"]
        if not tile.get("watered_today"):
            return ["WATER"]

    # Walk toward the most urgent tile: unwatered plant > ripe plant > empty.
    target = None
    best_key = None
    for x, y, t in gs.iter_tiles():
        if t is None:
            if gs.seeds.get(crop, 0) > 0:
                key = (2, abs(x - fx) + abs(y - fy))
            else:
                continue
        elif isinstance(t, dict) and t.get("kind") == "PLANT":
            if not t.get("watered_today"):
                key = (0, abs(x - fx) + abs(y - fy))
            elif _is_ripe(gs, t):
                key = (1, abs(x - fx) + abs(y - fy))
            else:
                continue
        else:
            continue
        if best_key is None or key < best_key:
            best_key = key
            target = (x, y)

    if target:
        step = _step_toward((fx, fy), target)
        if step:
            return [step]
    return ["PASS"]


def _market_orders(gs, crop, sell_cap):
    """Keep one seed stocked, sell the shed product in capped batches."""
    orders = []
    if gs.seeds.get(crop, 0) == 0 and gs.money >= CROPS[crop]["seed"]:
        orders.append(["BUY_SEED", crop, 1])
    in_shed = gs.shed.get(crop, 0)
    if in_shed > 0:
        orders.append(["SELL", crop, min(in_shed, sell_cap)])
    return orders


def make_loop_agent(crop, sell_cap=DEFAULT_SELL_CAP):
    """Factory: single-crop loop agent with the given parameters."""
    def agent(obs):
        try:
            gs = parse(obs)
            return {
                "farmer": _farmer_action(gs, crop),
                "hands": [],
                "market": _market_orders(gs, crop, sell_cap),
            }
        except Exception:
            return {"farmer": ["PASS"], "hands": [], "market": []}

    agent.__name__ = f"loop_{crop.lower()}_{sell_cap}"
    return agent


# ---------------------------------------------------------------------------
# M2 variant: planner-driven crop rotation + fertilizer + market module
# ---------------------------------------------------------------------------
def _fert_price(gs):
    return gs.prices.get("FERTILIZER", BASE_PRICES["FERTILIZER"])


def _fertilize_targets(gs, fert_price):
    """Watered plants whose remaining window pays for a bag."""
    return [(x, y) for x, y, t in gs.iter_tiles()
            if isinstance(t, dict) and t.get("kind") == "PLANT"
            and t.get("watered_today")
            and planner.should_fertilize(gs, t, fert_price)]


def _mix_farmer_action(gs):
    """M2 farmer: rotate into the best-scored held seed, keep plants
    watered, fertilize when economic, fetch bags from the shed when idle."""
    inv = gs.inventories[0] if gs.inventories else {}
    carry_fert = inv.get("FERTILIZER", 0)
    fert_price = _fert_price(gs)
    fx, fy = gs.farmer_pos
    tile = gs.tile_at(fx, fy)

    if isinstance(tile, dict) and tile.get("kind") == "PLANT":
        if _is_ripe(gs, tile):
            return ["HARVEST"]
        if not tile.get("watered_today"):
            return ["WATER"]
        if carry_fert > 0 and planner.should_fertilize(gs, tile, fert_price):
            return ["FERTILIZE"]

    held_seeds = [c for c, n in gs.seeds.items() if n > 0]
    plant_crop = planner.plant_choice(gs, held_seeds)

    if tile is None and plant_crop:
        return ["PLANT", plant_crop]

    # Walk toward the most urgent tile: unwatered > ripe > fertilizable
    # (only while carrying bags) > empty (only while holding seeds).
    target = None
    best_key = None
    for x, y, t in gs.iter_tiles():
        if isinstance(t, dict) and t.get("kind") == "PLANT":
            if not t.get("watered_today"):
                key = (0, abs(x - fx) + abs(y - fy))
            elif _is_ripe(gs, t):
                key = (1, abs(x - fx) + abs(y - fy))
            elif carry_fert > 0 and planner.should_fertilize(gs, t, fert_price):
                key = (2, abs(x - fx) + abs(y - fy))
            else:
                continue
        elif t is None and plant_crop:
            key = (3, abs(x - fx) + abs(y - fy))
        else:
            continue
        if best_key is None or key < best_key:
            best_key = key
            target = (x, y)
    if target:
        step = _step_toward((fx, fy), target)
        if step:
            return [step]

    # Idle with fertilizer in the shed and worthwhile targets: fetch bags.
    if (carry_fert == 0 and gs.shed.get("FERTILIZER", 0) > 0
            and _fertilize_targets(gs, fert_price)):
        if (fx, fy) in SHED_ACCESS_TILES:
            return ["PICKUP", "FERTILIZER",
                    min(2, gs.shed["FERTILIZER"])]
        shed_tile = min(SHED_ACCESS_TILES,
                        key=lambda p: abs(p[0] - fx) + abs(p[1] - fy))
        step = _step_toward((fx, fy), shed_tile)
        if step:
            return [step]
    return ["PASS"]


def make_value_mix_agent():
    """Factory: M2 value-crop mix (planner + fertilizer + market module)."""
    def agent(obs):
        try:
            gs = parse(obs)
            return {
                "farmer": _mix_farmer_action(gs),
                "hands": [],
                "market": market.market_orders(gs),
            }
        except Exception:
            return {"farmer": ["PASS"], "hands": [], "market": []}

    agent.__name__ = "value_crop_mix"
    return agent


# ---------------------------------------------------------------------------
# M3 variant: expansion (task pool + hired hands + land buys)
# ---------------------------------------------------------------------------
def _hand_action(gs, pos, jobs, unit_index):
    """One hired hand: tend the tile it stands on, else walk to its job.

    Hands never fertilize or fetch bags (the farmer owns that loop); their
    carried harvest auto-drops at the shed at end of day.
    """
    hx, hy = pos
    tile = gs.tile_at(hx, hy)
    if isinstance(tile, dict) and tile.get("kind") == "PLANT":
        if _is_ripe(gs, tile):
            return ["HARVEST"]
        if not tile.get("watered_today"):
            return ["WATER"]

    held_seeds = [c for c, n in gs.seeds.items() if n > 0]
    plant_crop = planner.plant_choice(gs, held_seeds)
    if tile is None and plant_crop:
        return ["PLANT", plant_crop]

    job = tasks.best_job(gs, (hx, hy), jobs, unit_index=unit_index)
    if job:
        step = _step_toward((hx, hy), (job[1], job[2]))
        if step:
            return [step]
    return ["PASS"]


def _expansion_farmer_action(gs, jobs):
    """Farmer in expansion mode: same standing-tile logic as the M2 mix,
    but walking targets come from the shared task pool so farmer and hands
    spread out instead of chasing the same tile."""
    inv = gs.inventories[0] if gs.inventories else {}
    carry_fert = inv.get("FERTILIZER", 0)
    fert_price = _fert_price(gs)
    fx, fy = gs.farmer_pos
    tile = gs.tile_at(fx, fy)

    if isinstance(tile, dict) and tile.get("kind") == "PLANT":
        if _is_ripe(gs, tile):
            return ["HARVEST"]
        if not tile.get("watered_today"):
            return ["WATER"]
        if carry_fert > 0 and planner.should_fertilize(gs, tile, fert_price):
            return ["FERTILIZE"]

    held_seeds = [c for c, n in gs.seeds.items() if n > 0]
    plant_crop = planner.plant_choice(gs, held_seeds)
    if tile is None and plant_crop:
        return ["PLANT", plant_crop]

    # Fertilize jobs belong to the farmer: extend the pool while carrying.
    pool = list(jobs)
    if carry_fert > 0:
        pool += [(2, x, y, "FERTILIZE")
                 for x, y in _fertilize_targets(gs, fert_price)]
        pool.sort()
    job = tasks.best_job(gs, (fx, fy), pool, unit_index=0)
    if job:
        step = _step_toward((fx, fy), (job[1], job[2]))
        if step:
            return [step]

    # Idle with fertilizer in the shed and worthwhile targets: fetch bags.
    if (carry_fert == 0 and gs.shed.get("FERTILIZER", 0) > 0
            and _fertilize_targets(gs, fert_price)):
        if (fx, fy) in SHED_ACCESS_TILES:
            return ["PICKUP", "FERTILIZER",
                    min(2, gs.shed["FERTILIZER"])]
        shed_tile = min(SHED_ACCESS_TILES,
                        key=lambda p: abs(p[0] - fx) + abs(p[1] - fy))
        step = _step_toward((fx, fy), shed_tile)
        if step:
            return [step]
    return ["PASS"]


def make_expansion_agent():
    """Factory: M3 expansion (task pool + hires + land buys)."""
    def agent(obs):
        try:
            gs = parse(obs)
            jobs = tasks.collect_jobs(gs)
            hands = [_hand_action(gs, pos, jobs, i + 1)
                     for i, pos in enumerate(gs.hand_positions)]
            return {
                "farmer": _expansion_farmer_action(gs, jobs),
                "hands": hands,
                "market": market.expansion_market_orders(gs),
            }
        except Exception:
            return {"farmer": ["PASS"], "hands": [], "market": []}

    agent.__name__ = "expansion"
    return agent


# ---------------------------------------------------------------------------
# M4 variant: value-crop mix + goose flock tended by one dedicated hand
# ---------------------------------------------------------------------------
def make_animal_mix_agent():
    """Factory: M2 mix farmer + dedicated animal hand + animal market."""
    def agent(obs):
        try:
            gs = parse(obs)
            hands = [animals.animal_hand_action(gs, pos, i + 1)
                     for i, pos in enumerate(gs.hand_positions)]
            return {
                "farmer": _mix_farmer_action(gs),
                "hands": hands,
                "market": animals.animal_mix_market_orders(gs),
            }
        except Exception:
            return {"farmer": ["PASS"], "hands": [], "market": []}

    agent.__name__ = "animal_mix"
    return agent


# ---------------------------------------------------------------------------
# V2 variant: meta route (three-quadrant staged herd + front-run sells)
# ---------------------------------------------------------------------------
def make_meta_route_agent():
    """Factory: meta route agent. The closure dict ``mem`` carries the
    cross-turn front-run bookkeeping; it is cleared at every episode start
    (day 0 / hour 0) inside route.meta_action."""
    mem = {}

    def agent(obs):
        try:
            gs = parse(obs)
            return route.meta_action(gs, mem)
        except Exception:
            return {"farmer": ["PASS"], "hands": [], "market": []}

    agent.__name__ = "meta_route"
    return agent


# Strategy registry: name -> agent(obs) callable. experiments.py may also
# race these against kaggle_environments built-ins ("random", "starter").
STRATEGIES = {
    "wheat_loop": make_loop_agent("WHEAT"),
    "carrot_loop": make_loop_agent("CARROT"),
    "tomato_loop": make_loop_agent("TOMATO"),
    "strawberry_loop": make_loop_agent("STRAWBERRY"),
    "melon_rush": make_loop_agent("MELON"),
    "value_crop_mix": make_value_mix_agent(),
    "expansion": make_expansion_agent(),
    "animal_mix": make_animal_mix_agent(),
    "meta_route": make_meta_route_agent(),
}