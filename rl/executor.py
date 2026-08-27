# -*- coding: utf-8 -*-
"""Macro action executor: flat RL action vector -> primitive action dict.

Shared by training (rl/env_wrapper.py) and submission (main.py via
policy_np.py). Every code path returns a legal action dict; invalid macro
combinations degrade to safe fallbacks (never raises).
"""

from agent.config import (
    ANIMALS,
    CROPS,
    LAND_BUY_RESERVE,
    LAND_PRICES,
    MAX_HIRES_PER_DAY,
    SHED_ACCESS_TILES,
    hire_cost,
)
from agent.state import GameState
from rl.action_space import (
    ANIMALS_ORDER,
    ANIMAL_NONE,
    BUILD_COOP,
    BUILD_NONE,
    BUILD_PASTURE,
    CROPS_ORDER,
    FARM_CLEAR_WEED,
    FARM_DEPOSIT,
    FARM_MAINTAIN,
    FARM_PLANT,
    FARM_PREP_FEED,
    FARM_PREP_FERT,
    IDX_ANIMAL,
    IDX_BUILD,
    IDX_BUY_LAND,
    IDX_CROP,
    IDX_FARM_MACRO,
    IDX_HIRE,
    IDX_SELL_START,
    N_BUILD,
    N_ANIMAL,
    N_CROP,
    N_FARM_MACRO,
    N_SELL_LEVEL,
    PRODUCTS_ORDER,
    SELL_BIG,
    SELL_BIG_CAP,
    SELL_SMALL,
    SELL_SMALL_CAP,
)

_MAX_MARKET_ORDERS = 10


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _step_toward(pos, target):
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


def _dist(pos, target):
    return abs(pos[0] - target[0]) + abs(pos[1] - target[1])


def _nearest(pos, candidates):
    best, best_d = None, None
    for c in candidates:
        d = _dist(pos, c)
        if best_d is None or d < best_d:
            best, best_d = c, d
    return best


def _is_ripe(tile, day):
    """Harvestable: has yield AND old enough (env silently rejects early
    HARVEST, so never emit it before first_yield_day)."""
    if not (isinstance(tile, dict) and tile.get("kind") == "PLANT"
            and tile.get("yield_units", 0) > 0):
        return False
    planted = tile.get("planted_day")
    if planted is None:
        return False
    return day - planted >= CROPS[tile["crop"]]["first_yield_day"]


# ---------------------------------------------------------------------------
# MAINTAIN: urgency scan
# ---------------------------------------------------------------------------
def _maintain_targets(gs):
    """Prioritized target list: (priority, (x, y))."""
    farmer_inv = gs.inventories[0] if gs.inventories else {}
    carry_wheat = farmer_inv.get("WHEAT", 0) > 0
    carry_fert = farmer_inv.get("FERTILIZER", 0) > 0
    out = []
    for x, y, t in gs.iter_tiles():
        if not isinstance(t, dict):
            continue
        if t.get("kind") == "PLANT":
            if not t.get("watered_today"):
                out.append((0, (x, y)))
            elif _is_ripe(t, gs.day):
                out.append((1, (x, y)))
            elif carry_fert and t.get("fertilized_until_day", -1) < gs.day \
                    and not _is_ripe(t, gs.day):
                out.append((4, (x, y)))
        elif "animal" in t:
            if not t.get("fed_today") and carry_wheat:
                out.append((2, (x, y)))
            elif t.get("fertilizer_available"):
                out.append((3, (x, y)))
        elif t.get("kind") == "WEED":
            out.append((5, (x, y)))
    out.sort(key=lambda item: (item[0], _dist(gs.farmer_pos, item[1])))
    return out


def _maintain_action(gs, idle_plant=None):
    """Water/harvest/feed/collect on the most urgent tile, else walk.

    idle_plant: optional list of crop names to plant when nothing urgent
    needs attention (mirrors main.py's "plant again once idle" behavior).
    """
    pos = gs.farmer_pos
    tile = gs.tile_at(*pos)
    farmer_inv = gs.inventories[0] if gs.inventories else {}

    # Immediate on-tile actions first.
    if isinstance(tile, dict):
        if tile.get("kind") == "PLANT":
            if _is_ripe(tile, gs.day):
                return ["HARVEST"]
            if not tile.get("watered_today"):
                return ["WATER"]
            if farmer_inv.get("FERTILIZER", 0) > 0 \
                    and tile.get("fertilized_until_day", -1) < gs.day:
                return ["FERTILIZE"]
        elif "animal" in tile:
            if not tile.get("fed_today") and farmer_inv.get("WHEAT", 0) > 0:
                return ["FEED"]
            if tile.get("fertilizer_available"):
                return ["COLLECT_FERTILIZER"]
        elif tile.get("kind") == "WEED":
            return ["DIG"]

    targets = _maintain_targets(gs)
    # Watering is the only truly urgent chore: when nothing needs water and
    # we hold seeds, keep planting even if ripe plants wait (mirrors
    # heuristic_policy's PLANT trigger so idle MAINTAIN stays competitive).
    urgent = [t for t in targets if t[0] == 0]
    if idle_plant and not urgent:
        held = [c for c in idle_plant if gs.seeds.get(c, 0) > 0]
        empties = gs.empty_tiles()
        if held and empties:
            crop = min(held, key=lambda c: CROPS[c]["seed"])
            if tile is None:
                return ["PLANT", crop]
            step = _step_toward(pos, _nearest(pos, empties))
            if step:
                return [step]
    if targets:
        step = _step_toward(pos, targets[0][1])
        if step:
            return [step]
    # Idle fallback: keep planting while we hold any seed (cheapest first,
    # mirroring main.py's "plant again once idle" behavior).
    if idle_plant:
        held = [c for c in idle_plant if gs.seeds.get(c, 0) > 0]
        if held:
            crop = min(held, key=lambda c: CROPS[c]["seed"])
            if tile is None:
                return ["PLANT", crop]
            empties = gs.empty_tiles()
            if empties:
                step = _step_toward(pos, _nearest(pos, empties))
                if step:
                    return [step]
    return ["PASS"]


# ---------------------------------------------------------------------------
# Farmer macro expansion
# ---------------------------------------------------------------------------
def _shed_access_reachable(gs):
    return [(x, y) for (x, y) in SHED_ACCESS_TILES if gs.is_unlocked(x, y)]


def _rl_farmer_action(gs, macro, crop_idx, seed_orders):
    """Return (farmer_action, wasted) for the given macro head."""
    pos = gs.farmer_pos
    tile = gs.tile_at(*pos)
    farmer_inv = gs.inventories[0] if gs.inventories else {}
    carried = gs.carried_inventory_total(0)

    if macro == FARM_DEPOSIT:
        if carried == 0:
            return _maintain_action(gs), True
        if pos in SHED_ACCESS_TILES:
            return ["DROP"], False
        target = _nearest(pos, _shed_access_reachable(gs))
        if target:
            step = _step_toward(pos, target)
            if step:
                return [step], False
        return ["PASS"], True

    if macro == FARM_PREP_FEED or macro == FARM_PREP_FERT:
        item = "WHEAT" if macro == FARM_PREP_FEED else "FERTILIZER"
        if pos in SHED_ACCESS_TILES:
            if gs.shed.get(item, 0) > 0:
                want = 12 if item == "WHEAT" else 6
                return ["PICKUP", item, min(want, gs.shed[item])], False
            return _maintain_action(gs), True
        target = _nearest(pos, _shed_access_reachable(gs))
        if target:
            step = _step_toward(pos, target)
            if step:
                return [step], False
        return ["PASS"], True

    if macro == FARM_CLEAR_WEED:
        weeds = gs.weeds()
        if not weeds:
            return _maintain_action(gs), True
        if isinstance(tile, dict) and tile.get("kind") == "WEED":
            return ["DIG"], False
        target = _nearest(pos, weeds)
        step = _step_toward(pos, target)
        if step:
            return [step], False
        return ["PASS"], True

    if macro == FARM_PLANT:
        crop = CROPS_ORDER[min(crop_idx, N_CROP - 1)]
        if tile is None and gs.seeds.get(crop, 0) > 0:
            return ["PLANT", crop], False
        if gs.seeds.get(crop, 0) == 0:
            # Auto-top-up: market orders resolve after unit actions, so the
            # seed is available next turn; walk to an empty tile meanwhile.
            if gs.money >= CROPS[crop]["seed"]:
                seed_orders.append(["BUY_SEED", crop, 1])
        empties = gs.empty_tiles()
        if empties:
            target = _nearest(pos, empties)
            if target == pos:
                return ["PASS"], True   # empty tile but no seed yet
            step = _step_toward(pos, target)
            if step:
                return [step], False
        return _maintain_action(gs), True

    if macro == FARM_MAINTAIN:  # heuristic baseline plants wheat when idle
        return _maintain_action(gs, idle_plant=["WHEAT"]), False
    return _maintain_action(gs), False


# ---------------------------------------------------------------------------
# Market / ops expansion
# ---------------------------------------------------------------------------
def _rl_sell_orders(gs, action):
    orders = []
    for idx, product in enumerate(PRODUCTS_ORDER):
        level = int(action[IDX_SELL_START + idx])
        if level <= 0:
            continue
        stock = gs.shed.get(product, 0)
        if stock <= 0:
            continue
        cap = SELL_BIG_CAP if level >= SELL_BIG else SELL_SMALL_CAP
        orders.append(["SELL", product, min(stock, cap)])
    return orders


def _ops_orders(gs, action):
    orders = []
    if int(action[IDX_HIRE]) and gs.hires_today < MAX_HIRES_PER_DAY \
            and gs.money >= hire_cost(gs.hires_today):
        orders.append(["HIRE"])
    if int(action[IDX_BUY_LAND]) and len(gs.unlocked_quadrants) < 4:
        price = LAND_PRICES[len(gs.unlocked_quadrants) - 1]
        if gs.money >= price + LAND_BUY_RESERVE:
            orders.append(["BUY_LAND"])
    animal_idx = int(action[IDX_ANIMAL])
    if ANIMAL_NONE < animal_idx < N_ANIMAL:
        name = ANIMALS_ORDER[animal_idx - 1]
        need_kind = ANIMALS[name]["structure"]
        has_home = any(t.get("kind") == need_kind
                       for _, _, t in gs.my_structures())
        n_animals = len(gs.my_animals())
        if has_home and n_animals < 6 and gs.money >= ANIMALS[name]["cost"] \
                and gs.shed.get(name, 0) == 0:
            orders.append(["BUY_ANIMAL", name, 1])
    return orders


def _maybe_build(gs, action, farmer_action):
    """Use an idle farmer turn to raise a free structure on an empty tile."""
    if farmer_action != ["PASS"]:
        return farmer_action
    build = int(action[IDX_BUILD])
    if build == BUILD_NONE or build >= N_BUILD:
        return farmer_action
    pos = gs.farmer_pos
    tile = gs.tile_at(*pos)
    op = "BUILD_COOP" if build == BUILD_COOP else "BUILD_PASTURE"
    if tile is None:
        return [op]
    empties = gs.empty_tiles()
    if empties:
        step = _step_toward(pos, _nearest(pos, empties))
        if step:
            return [step]
    return farmer_action


def _maybe_place_animal(gs, farmer_action):
    """If carrying an animal and standing on its empty structure, place it."""
    if farmer_action != ["PASS"]:
        return farmer_action
    farmer_inv = gs.inventories[0] if gs.inventories else {}
    tile = gs.tile_at(*gs.farmer_pos)
    for name in ANIMALS_ORDER:
        if farmer_inv.get(name, 0) > 0 and isinstance(tile, dict) \
                and tile.get("kind") == ANIMALS[name]["structure"] \
                and "animal" not in tile:
            return ["PLACE", name]
    return farmer_action


def _pickup_waiting_animal(gs, farmer_action):
    """Bought animals wait in the shed; fetch one when at the shed with room."""
    if farmer_action != ["PASS"]:
        return farmer_action
    if gs.farmer_pos not in SHED_ACCESS_TILES:
        return farmer_action
    farmer_inv = gs.inventories[0] if gs.inventories else {}
    carrying_animal = any(farmer_inv.get(a, 0) > 0 for a in ANIMALS_ORDER)
    if carrying_animal:
        return farmer_action
    for name in ANIMALS_ORDER:
        if gs.shed.get(name, 0) > 0:
            need_kind = ANIMALS[name]["structure"]
            if any(t.get("kind") == need_kind for _, _, t in gs.my_structures()):
                return ["PICKUP", name, 1]
    return farmer_action


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def execute(gs, action):
    """Expand a flat macro action into the game action dict.

    Returns (action_dict, meta) where meta["wasted"] marks a turn whose
    macro intent could not be carried out (used for reward shaping).
    """
    if not isinstance(gs, GameState):
        gs = GameState(gs)
    action = list(action)
    macro = int(action[IDX_FARM_MACRO]) % N_FARM_MACRO
    crop_idx = int(action[IDX_CROP]) % N_CROP

    seed_orders = []
    # MAINTAIN keeps the wheat loop running: top up one seed whenever empty
    # (mirrors the M1 skeleton market logic).
    if macro == FARM_MAINTAIN and gs.seeds.get("WHEAT", 0) == 0 \
            and gs.money >= CROPS["WHEAT"]["seed"]:
        seed_orders.append(["BUY_SEED", "WHEAT", 1])
    farmer, wasted = _rl_farmer_action(gs, macro, crop_idx, seed_orders)
    farmer = _maybe_place_animal(gs, farmer)
    farmer = _pickup_waiting_animal(gs, farmer)
    farmer = _maybe_build(gs, action, farmer)

    orders = seed_orders + _ops_orders(gs, action) + _rl_sell_orders(gs, action)
    orders = orders[:_MAX_MARKET_ORDERS]

    return ({"farmer": farmer, "hands": [], "market": orders},
            {"wasted": wasted or farmer == ["PASS"]})
