# -*- coding: utf-8 -*-
"""M4 animal run: a small goose flock tended by one dedicated hand.

Economics (measured from kaggriculture.py): every surviving animal yields
1 fertilizer per day (refreshed unconditionally) plus its product on
production days, in exchange for 1 wheat of feed per day; two unfed days
in a row and it escapes. A goose (cost 300, egg daily from day 4) nets
roughly egg 50 + fertilizer 100 - feed 25 = 125/day, paying back in ~3
days, so a fibonacci-cheap dedicated hand is well worth it.

Flow: BUILD_COOP on an empty tile -> BUY_ANIMAL (arrives in the shed) ->
PICKUP at a shed-access tile -> PLACE on the empty coop -> daily
FEED/COLLECT_FERTILIZER/HARVEST/CARE loop. All private names carry the
``_an_`` prefix: the packaged single file flattens every module into one
namespace and un-prefixed helpers collide (see EXPERIENCE 10).
"""

from agent.config import (
    ANIMALS,
    ANIMAL_BUY_HORIZON,
    ANIMAL_CASH_RESERVE,
    ANIMAL_TARGET_COUNT,
    BASE_PRICES,
    CASH_RESERVE,
    ENDGAME_DUMP_DAY,
    FEED_BUFFER_DAYS,
    FIRST_GOOSE_DAY,
    MAX_MARKET_ORDERS,
    SHED_ACCESS_TILES,
    hire_cost,
)
from agent.market import MAX_FERT_STOCK, market_orders


def _an_step_toward(pos, target):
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


def _an_shed_fetch(gs, pos, item, n):
    """Walk to the shed and pick up `item`, or PICKUP when already there."""
    fx, fy = pos
    if (fx, fy) in SHED_ACCESS_TILES:
        stock = gs.shed.get(item, 0)
        if stock > 0:
            return ["PICKUP", item, min(n, stock)]
        return ["PASS"]
    shed_tile = min(SHED_ACCESS_TILES,
                    key=lambda p: abs(p[0] - fx) + abs(p[1] - fy))
    step = _an_step_toward((fx, fy), shed_tile)
    return [step] if step else ["PASS"]


def _an_goose_pipeline(gs):
    """Geese placed + carried + waiting in the shed."""
    carried = sum(inv.get("GOOSE", 0) for inv in gs.inventories)
    return len(gs.my_animals()) + carried + gs.shed.get("GOOSE", 0)


def _an_urgency(tile):
    """Service urgency of an animal tile (lower = serve first)."""
    if not tile.get("fed_today"):
        return 0
    if tile.get("fertilizer_available"):
        return 1
    if tile.get("yield_units", 0) > 0:
        return 2
    if not tile.get("cared_today"):
        return 3
    return 9


def animal_hand_action(gs, pos, unit_index):
    """Dedicated animal hand: full goose lifecycle, nothing else."""
    hx, hy = pos
    inv = gs.inventories[unit_index] if unit_index < len(gs.inventories) else {}
    tile = gs.tile_at(hx, hy)
    animals = gs.my_animals()

    # 1. Service the animal we stand on: feed > collect > harvest > care.
    if isinstance(tile, dict) and "animal" in tile:
        if not tile.get("fed_today") and inv.get("WHEAT", 0) > 0:
            return ["FEED"]
        if tile.get("fertilizer_available"):
            return ["COLLECT_FERTILIZER"]
        if tile.get("yield_units", 0) > 0:
            return ["HARVEST"]
        if tile.get("fed_today") and not tile.get("cared_today"):
            return ["CARE"]

    # 2. Restock carried wheat before walking the feeding round.
    unfed = sum(1 for _x, _y, t in animals if not t.get("fed_today"))
    if inv.get("WHEAT", 0) < unfed and gs.shed.get("WHEAT", 0) > 0:
        return _an_shed_fetch(gs, (hx, hy), "WHEAT", unfed)

    # 3. Walk to the most urgent animal.
    best_key, best_pos = None, None
    for x, y, t in animals:
        urg = _an_urgency(t)
        if urg >= 9:
            continue
        key = (urg, abs(x - hx) + abs(y - hy))
        if best_key is None or key < best_key:
            best_key, best_pos = key, (x, y)
    if best_pos:
        step = _an_step_toward((hx, hy), best_pos)
        if step:
            return [step]

    # 4. Build coops up to the flock target (structures are free).
    structures = gs.my_structures()
    if len(structures) + _an_goose_pipeline(gs) < ANIMAL_TARGET_COUNT:
        if tile is None:
            return ["BUILD_COOP"]
        empties = gs.empty_tiles()
        if empties:
            target = min(empties,
                         key=lambda p: abs(p[0] - hx) + abs(p[1] - hy))
            step = _an_step_toward((hx, hy), target)
            if step:
                return [step]
        return ["PASS"]

    # 5. Place a carried goose on an empty coop.
    if inv.get("GOOSE", 0) > 0:
        if (isinstance(tile, dict) and tile.get("kind") == "COOP"
                and "animal" not in tile):
            return ["PLACE", "GOOSE"]
        if structures:
            target = min(structures,
                         key=lambda s: abs(s[0] - hx) + abs(s[1] - hy))[:2]
            step = _an_step_toward((hx, hy), target)
            if step:
                return [step]
        return ["PASS"]

    # 6. Fetch a bought goose from the shed when a coop is free.
    if gs.shed.get("GOOSE", 0) > 0 and structures:
        return _an_shed_fetch(gs, (hx, hy), "GOOSE", 1)

    return ["PASS"]


def animal_mix_market_orders(gs):
    """Animal-run market flow on top of the standard mix orders."""
    orders = []
    day = gs.day

    # 1. One dedicated hand, re-hired daily until the endgame dump.
    if 2 <= day < ENDGAME_DUMP_DAY - 1 and not gs.hand_positions:
        cost = hire_cost(gs.hires_today)
        if gs.money >= cost + CASH_RESERVE:
            orders.append(["HIRE"])

    # 2. Buy geese while the season can still pay them back.
    pipeline = _an_goose_pipeline(gs)
    if (FIRST_GOOSE_DAY <= day <= ANIMAL_BUY_HORIZON
            and pipeline < ANIMAL_TARGET_COUNT
            and gs.money >= ANIMALS["GOOSE"]["cost"] + ANIMAL_CASH_RESERVE):
        orders.append(["BUY_ANIMAL", "GOOSE", 1])

    # 3. Feed buffer: buy wheat when the flock would run dry.
    short = pipeline * FEED_BUFFER_DAYS - gs.wheat_stock()
    if short > 0:
        price = gs.prices.get("WHEAT", BASE_PRICES["WHEAT"])
        qty = min(short, 4)
        if gs.money >= qty * price + CASH_RESERVE:
            orders.append(["BUY_PRODUCT", "WHEAT", qty])

    # 4. Standard mix flow (seeds / fertilizer / sells).
    orders += market_orders(gs)

    # 5. Sell fertilizer the flock produces beyond our crop needs.
    excess = gs.fertilizer_stock() - MAX_FERT_STOCK
    if excess > 0:
        orders.append(["SELL", "FERTILIZER", min(excess, 2)])

    return orders[:MAX_MARKET_ORDERS]
