# -*- coding: utf-8 -*-
"""V2.00 meta route: three-quadrant staged herd economy + front-run sells.

Reconstruction of the leaderboard meta (2026-08-28 survey of the top
public notebooks, scores 2578-2913): production converges on three
quadrants (never SE), a staged herd of ~8 cows / ~4 sheep, wheat for feed
plus strawberry/melon premium lines, and ~10 fibonacci-cheap hands hired
daily. The deciding edge is market timing: the shared market prices each
unit by current inventory and settles orders slot-by-slot, so premium
goods (milk/wool/strawberry/melon) must leave one turn *before* the
opponent's expected dump, with totals conserved across turns.

Engine facts this module relies on (verified in kaggriculture.py):
* WATER adds +1 yield to one-time crops only inside the age window
  [(max_yield_day+1)//2, max_yield_day]; otherwise it only prevents death.
* SELL commits from private["shed"]; carried goods auto-drop at day end.
* BUY_PRODUCT / BUY_ANIMAL fail silently when the shed is full.
* Each animal yields 1 fertilizer per day unconditionally; two unfed
  days and it escapes; CARE after feeding gives +1 next production.

All private names carry the ``_rt_`` prefix: the packaged single file
flattens every module into one namespace (see EXPERIENCE 10).
"""

from agent.config import (
    BASE_PRICES,
    CROPS,
    MAX_MARKET_ORDERS,
    SHED_ACCESS_TILES,
    SHOPS,
    hire_cost,
)
from agent.planner import MARKET_PARAMS, model_price

# -- meta route skeleton -----------------------------------------------------
# Constants below marked (V2.04 DE) were tuned by differential evolution
# over the simulator (scripts/heuristic_search.py round 1: 15 gens x 12
# candidates x seeds 3/7/11/23/31 vs pass, best 63310 vs baseline 48167;
# held-out seeds 5/17/42 improved 45107 -> 58963, vs starter 7/23
# 49906 -> 65456).
META_COW_TARGET = 7        # (V2.04 DE: 8)
META_SHEEP_TARGET = 5      # (V2.04 DE: 4)
META_WHEAT_TILES = 11      # (V2.04 DE: 14)
META_STRAWBERRY_TILES = 10
META_MELON_TILES = 5       # (V2.04 DE: 4)
META_HIRE_TARGET = 9       # hard cap from day 6 (V2.04 DE: 10);
                           # _rt_hire_target scales below it
META_NE_DAY = 2          # buy NE quadrant (1000) from this day
META_SW_DAY = 5          # buy SW quadrant (2000) from this day (DE: 6)
# Planting cutoffs = deadline minus the crop's ripening time; seed buys
# stop then too (V2.02 diagnostic: 600 coins of seeds left unplanted).
META_WHEAT_SEED_CUTOFF = 23   # 29 - max_yield_day(4) - 2 planting days
META_STRAWBERRY_CUTOFF = 12   # (V2.04 DE: 8) longer window is profitable
                              # once the floors below move goods faster
META_MELON_CUTOFF = 3         # (V2.04 DE: 2)
META_MELON_SEED_CUTOFF = 3    # (V2.04 DE: 2) seeds arrive in plant window
META_SHEEP_CUTOFF = 10        # (V2.04 DE: 15) later sheep sat unsold less
                              # often than the conservative cutoff implied
# Engine refresh runs at every day rollover: an animal fed on day N earns
# its yield on the day-(N+1) refresh (verified in _daily_refresh_animals).
# Feeding on the last day therefore buys a day-30 production nobody can
# harvest, while day-28 feeding is still worth it -- the day-29 refresh is
# harvested by the final-day yield-1 rule below. Defined after
# META_LAST_DAY; see _rt_feed_open.
META_DUMP_DAY = 28       # stop buying, liquidate everything
META_LAST_DAY = 29       # final playable day (720 steps = 30 days)
META_FEED_STOP_DAY = META_LAST_DAY
META_BANK_HOUR = 13      # (V2.04 DE: 12) day-29 hour after which every
                         # bag must reach the shed
META_SELL_CAP = 9        # (V2.04 DE: 12) per-order cap; smaller orders
                         # hold the price curve up better
META_FERT_KEEP = 3       # (V2.04 DE: 2) shed fertilizer bags kept
# Sell floors as fractions of the base price. Kept as module constants so
# the evolution harness can overwrite them per candidate. Values are the
# V2.04 DE optimum: floors run lower than V2.03 (goods leave earlier and
# avoid the endgame dump) except fertilizer, whose raised floor keeps it
# for the larger animal herd's care/fert cycle.
META_FLOOR_NORMAL = 0.7094  # normal flow selling (V2.03: 0.8)
META_FLOOR_TOWN = 0.3362    # an unlocked shop consumes the product
META_FLOOR_DUMP = 0.3095    # rival is dumping: get out now
META_FLOOR_WHEAT = 0.7186   # wheat surplus above the feed reserve
META_FLOOR_FERT = 0.7883    # (V2.03: 0.35) hold fert for the herd instead
META_STALL_RELIEF_TURNS = 57.3527  # stall turns for full floor relief
META_STALL_MIN = 0.382             # floor bottoms out here

# V2.05 market timing layer (replicates the public top-notebook meta of
# spread sell timing and selling into scarcity windows):
# * Pacing caps each turn's premium sell volume to stock spread over the
#   next META_PACE_HORIZON days, so a full shed stops crashing its own
#   price in one window; the town eats inventory down between windows.
# * Momentum compares the current price against META_MOMENTUM_WINDOW
#   turns ago: rising price is the rival's scarcity window -- push the
#   line out at the lower boost floor before it closes; falling price
#   holds at the raise floor until the stall relief takes over (the
#   dump branch above still overrides both on a detected rival dump).
META_PACE_ON = 1              # 0 = V2.04 greedy fills
META_PACE_HORIZON = 4         # spread sellable stock over the next N days
META_MOMENTUM_ON = 1          # 0 = V2.04 static floors
META_MOMENTUM_WINDOW = 12     # turns of price history for the comparison
META_FLOOR_BOOST = 0.45       # price rising: sell hard into the window
META_FLOOR_RAISE = 0.80       # price falling: hold for the recovery

# V2.06 online opponent model: the dump detector in _rt_begin_turn is
# reactive (the inventory already jumped, the price already broke).
# This layer fronts the dump instead, from obs signals only so the run
# stays deterministic:
# * Rhythm front-run: confirmed rival dumps are booked as (day, hour)
#   events; when the current clock sits in the hour neighbourhood of a
#   recent event the repeat is anticipated and the line sells at
#   META_FLOOR_PRED one turn before the price breaks.
# * Stock surge: the rival's net accumulation over the last
#   META_SURGE_SPAN turns outruns their historical pace -- the dump is
#   being banked, so sell at the dump floor while prices still hold.
META_OPPMODEL_ON = 1          # 0 = V2.05 reactive detection only
META_PRED_WINDOW_HOUR = 2     # hour neighbourhood for the rhythm hit
META_PRED_MIN_N = 1           # booked events needed before predicting
META_FLOOR_PRED = 0.35        # sell floor on a predicted dump
META_SURGE_SPAN = 8           # turns watched for the accumulation pace
META_SURGE_MULT = 2.0         # recent pace / historical pace trigger
META_SURGE_MIN = 12           # absolute gain filter against noise

# Hand ramp: day -> hands on payroll (fibonacci daily cost).
# V2.04 DE evolved {1:4, 2:9, 3:9, 4:9, 5:10}: hire hard on day 2
# (raw D2=9, cumulative-max flattens D3/D4 to 9), slightly slower day 1.
META_HIRE_RAMP = {0: 0, 1: 4, 2: 9, 3: 9, 4: 9, 5: 10}

PREMIUM = ("MILK", "WOOL", "STRAWBERRY", "MELON")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _rt_step_toward(pos, target):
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


def _rt_go(pos, target, action):
    """Act when standing on target, otherwise take one step toward it."""
    if tuple(pos) == tuple(target):
        return action
    step = _rt_step_toward(pos, target)
    return [step] if step else ["PASS"]


def _rt_shed_fetch(gs, pos, item, n):
    """Walk to the shed and PICKUP `item` (or PICKUP when already there)."""
    if tuple(pos) in SHED_ACCESS_TILES:
        stock = gs.shed.get(item, 0)
        return ["PICKUP", item, min(n, stock)] if stock > 0 else ["PASS"]
    shed_tile = min(SHED_ACCESS_TILES,
                    key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
    return _rt_go(pos, shed_tile, ["PASS"])


def _rt_animals_of(gs, species):
    return [(x, y, t) for x, y, t in gs.my_animals()
            if t.get("animal") == species]


def _rt_pipeline(gs, species):
    """Placed + carried + shed: everything that will eventually stand."""
    carried = sum(inv.get(species, 0) for inv in gs.inventories)
    return len(_rt_animals_of(gs, species)) + carried + gs.shed.get(species, 0)


def _rt_herd(gs):
    return len(gs.my_animals())


def _rt_wheat_stock(gs):
    return gs.wheat_stock()


def _rt_hire_target(gs):
    """Workload-scaled crew. A fixed 10 idled 20-60% of hand-turns all
    season and 85-91% on the last day (V2.02 diagnostic, ~3550 coins of
    wages), so size the crew to the standing field/animal work. The last
    day keeps only a small banking/harvest crew -- planting has stopped,
    there is no wave left to staff for."""
    day = gs.day
    if day >= META_LAST_DAY:
        return 8      # keepers for the herd plus field/banking hands
    ramp = META_HIRE_RAMP.get(day, META_HIRE_TARGET)
    # /3 per plant (not /4): V2.03 first pass stalled at 6 hands while
    # the 25-tile wheat field demanded ~9 and seed 7 dropped 3100 coins.
    need = ((len(gs.my_plants()) + 2) // 3
            + (len(gs.my_animals()) + 3) // 4 + 2)
    return min(ramp, max(2, need))


def _rt_animal_service(gs, tile, backlog):
    """Next service for one animal tile, in meta priority order. On the
    last day feeding buys nothing (META_FEED_STOP) and even a single
    yield unit is worth taking -- the normal >=2 threshold exists to
    bundle rounds, and there are no rounds left."""
    last_day = gs.day >= META_LAST_DAY
    if not tile.get("fed_today") and not last_day:
        return "feed"
    if tile.get("yield_units", 0) >= (1 if last_day else 2):
        return "harvest"
    if tile.get("fertilizer_available"):
        return "fert"
    if not tile.get("cared_today") and not last_day:
        return "care"
    return None


def _rt_dies_unwatered(tile):
    """True when missing today's water kills the plant at day rollover.
    The engine raises consecutive_unwatered every dry day and weeds the
    plant at 2 -- the planting day already counts as one dry day."""
    return tile.get("consecutive_unwatered", 1) >= 1


def _rt_ripe(gs, tile):
    info = CROPS[tile["crop"]]
    age = gs.day - tile["planted_day"]
    if info["ongoing"]:
        return tile.get("yield_units", 0) >= 2
    return age >= info["max_yield_day"] and tile.get("yield_units", 0) > 0


def _rt_crop_deadline_ok(gs, tile):
    """Can this plant still produce value before the season ends? Judge
    by the plant's own ripening day, not the current day -- a wheat
    planted day 23 ripens day 27 and is still worth watering/harvesting
    even when only two days remain. One-time crops die on their own
    clock (engine decays yield every second step once max_yield_day
    passes); ongoing crops only pay for a water if the next production
    day still falls inside the season."""
    info = CROPS[tile["crop"]]
    planted = tile.get("planted_day", gs.day)
    season_left = META_LAST_DAY - gs.day
    if info["ongoing"]:
        if tile.get("yield_units", 0) > 0:
            return True
        days_since = gs.day - planted - info["first_yield_day"]
        if days_since < 0:
            return -days_since <= season_left
        return info["interval"] - (days_since % info["interval"]) <= season_left
    return planted + info["max_yield_day"] <= META_LAST_DAY


def _rt_town_wants(gs, item):
    """True when an unlocked shop consumes this product (shop names map to
    product lists via the official SHOPS table)."""
    for shop in gs.unlocked_shops:
        if item in SHOPS.get(shop, []):
            return True
    return False


def _rt_plant_gap(gs, crop):
    return max(0, {"WHEAT": META_WHEAT_TILES,
                   "STRAWBERRY": META_STRAWBERRY_TILES,
                   "MELON": META_MELON_TILES}[crop]
               - gs.crop_counts().get(crop, 0))


def _rt_plan_crop(gs):
    """Next crop for an empty tile, following the meta planting order.
    Never plant anything that cannot ripen before the season ends --
    late wheat planted past day 25 is pure waste (engine removes it
    unharvested once max_yield_day passes)."""
    day = gs.day
    if day <= META_MELON_CUTOFF and _rt_plant_gap(gs, "MELON") > 0:
        return "MELON"
    if (_rt_plant_gap(gs, "WHEAT") > 0
            and CROPS["WHEAT"]["max_yield_day"] <= META_LAST_DAY - day):
        return "WHEAT"
    if day <= META_STRAWBERRY_CUTOFF and _rt_plant_gap(gs, "STRAWBERRY") > 0:
        return "STRAWBERRY"
    return None


# ---------------------------------------------------------------------------
# Turn coordinator
# ---------------------------------------------------------------------------
def _rt_begin_turn(gs, mem, claims):
    """Cross-turn state maintenance + per-turn claim sets (collision-free
    task assignment for units that act on the same turn)."""
    if gs.day == 0 and gs.hour == 0:
        mem.clear()
    prev = mem.get("prev_inv")
    dump = {}
    if prev is not None:
        events = mem.setdefault("dump_events", {})
        inv_hist = mem.setdefault("inv_hist", {})
        for item in PREMIUM:
            sold = mem.get("prev_sell", {}).get(item, 0)
            delta = gs.inventory.get(item, 0) - prev.get(item, 0)
            net = delta - sold
            inv_hist.setdefault(item, []).append(net)
            if net >= 5:  # inventory grew beyond our own sales
                dump[item] = True
                if META_OPPMODEL_ON:
                    events.setdefault(item, []).append((gs.day, gs.hour))
    mem["dump"] = dump
    mem["prev_inv"] = dict(gs.inventory)
    claims.clear()
    claims.setdefault("animal", set())
    claims.setdefault("field", set())
    claims.setdefault("shed", set())
    claims.setdefault("structure", set())


def _rt_coord(gs, mem):
    """Split the animal crew into fixed roles.

    keeper  -- feeds/harvests/collects fertilizer/cares for the placed
               herd; one keeper per four animals so nobody starves.
    porters -- the pure build/fetch/place pipeline; they never touch
               services, so deployment throughput no longer competes
               with daily chores (the starvation of earlier revisions).
    """
    backlog = gs.shed.get("COW", 0) + gs.shed.get("SHEEP", 0)
    services = []
    for x, y, t in gs.my_animals():
        svc = _rt_animal_service(gs, t, backlog)
        if svc is None:
            continue
        services.append((svc, x, y))
    order = {"feed": 0, "harvest": 1, "fert": 2, "care": 3}
    services.sort(key=lambda s: order[s[0]])
    # Final day: every yield unit is banked by hand, so crew the herd
    # denser than the feeding ratio (one keeper per three animals).
    if gs.day >= META_LAST_DAY:
        keepers = max(1, (len(gs.my_animals()) + 2) // 3)
    else:
        keepers = max(1, (len(gs.my_animals()) + 3) // 4)
    return services, keepers


def _rt_feed_resupply(gs, pos, inv, claims):
    """Grab wheat from the shed before walking the feeding round."""
    free = [t for t in SHED_ACCESS_TILES if t not in claims.get("shed", ())]
    if not free:
        free = list(SHED_ACCESS_TILES)
    shed_tile = min(free,
                    key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
    claims.setdefault("shed", set()).add(shed_tile)
    return _rt_go(pos, shed_tile, ["PICKUP", "WHEAT", 4])


def _rt_animal_unit(gs, pos, unit_index, services, mem, claims, role):
    inv = gs.inventories[unit_index] if unit_index < len(gs.inventories) else {}
    tile = gs.tile_at(pos[0], pos[1])

    if role == "keeper":
        return _rt_keeper_unit(gs, pos, inv, tile, services, claims)
    return _rt_porter_unit(gs, pos, inv, tile, claims)


def _rt_keeper_unit(gs, pos, inv, tile, services, claims):
    """Dedicated herd servant: feed > harvest > fertilizer > care."""
    last_day = gs.day >= META_LAST_DAY
    # Banking. Mid-game keepers never bank products: carried goods
    # auto-drop into the shed at day end for free and sell next day.
    # On the final day that free drop lands AFTER the last market
    # settlement and is unsellable (V2.03 first passes left up to 1680
    # coins carried at day end), so loads must reach the shed by hand.
    # This must outrank the standing-tile service below: the walk to the
    # shed crosses pasture tiles, and harvesting every animal passed
    # kept the keeper from ever arriving (V2.03 trace). Batch two units
    # per trip while there is time -- a trip per single unit halved the
    # day-29 harvest throughput. Fertilizer is cheap: bank it only in
    # bundles of two or from hour 18 so it never delays a premium
    # banking trip (V2.03 left 1480 coins carried because FERT bags
    # filled the batch first); hard cutoff at hour 22 -- anything still
    # on a keeper then must reach the shed before rollover.
    carried = sum(inv.values()) if last_day \
        else sum(v for k, v in inv.items() if k != "WHEAT")
    if last_day and carried > 0:
        value = carried - inv.get("FERTILIZER", 0)
        if value >= 2 or carried >= 2 \
                or gs.hour >= (18 if value == 0 else 12) \
                or gs.hour >= 22:
            if tuple(pos) in SHED_ACCESS_TILES:
                return ["DROP"]
            shed_tile = min(SHED_ACCESS_TILES,
                            key=lambda p: abs(p[0] - pos[0])
                            + abs(p[1] - pos[1]))
            return _rt_go(pos, shed_tile, ["DROP"])

    # Service the animal we stand on (final day: yield 1 counts).
    if isinstance(tile, dict) and "animal" in tile:
        svc = _rt_animal_service(gs, tile, 0)
        if svc == "feed" and inv.get("WHEAT", 0) > 0:
            return ["FEED"]
        if svc == "harvest":
            return ["HARVEST"]
        if svc == "fert":
            return ["COLLECT_FERTILIZER"]
        if svc == "care":
            return ["CARE"]

    unfed = sum(1 for _x, _y, t in gs.my_animals() if not t.get("fed_today"))
    if not last_day and inv.get("WHEAT", 0) < unfed \
            and gs.shed.get("WHEAT", 0) > 0:
        return _rt_feed_resupply(gs, pos, inv, claims)

    # Walk to the first unclaimed service target.
    for svc, x, y in services:
        if (x, y) in claims["animal"]:
            continue
        if svc == "feed" and inv.get("WHEAT", 0) <= 0:
            continue
        claims["animal"].add((x, y))
        if svc == "feed":
            return _rt_go(pos, (x, y), ["FEED"])
        if svc == "harvest":
            return _rt_go(pos, (x, y), ["HARVEST"])
        if svc == "fert":
            return _rt_go(pos, (x, y), ["COLLECT_FERTILIZER"])
        return _rt_go(pos, (x, y), ["CARE"])
    help_out = _rt_field_help(gs, pos, claims)
    return help_out if help_out else ["PASS"]


def _rt_porter_unit(gs, pos, inv, tile, claims):
    """Pure placement pipeline: deliver a carried animal, else build the
    next pasture, else fetch the next shed animal. Never services the
    herd -- keepers own that."""
    carried_species = [s for s in ("COW", "SHEEP") if inv.get(s, 0) > 0]
    if carried_species:
        if (isinstance(tile, dict)
                and tile.get("kind") == "PASTURE"
                and "animal" not in tile):
            return ["PLACE", carried_species[0]]
        free = [s for s in gs.my_structures()
                if (s[0], s[1]) not in claims["structure"]]
        if free:
            target = min(free,
                         key=lambda s: abs(s[0] - pos[0]) + abs(s[1] - pos[1]))
            claims["structure"].add((target[0], target[1]))
            return _rt_go(pos, target[:2], ["PLACE", carried_species[0]])
        # No empty pasture: return the animal to the shed and go build.
        if tuple(pos) in SHED_ACCESS_TILES:
            return ["PLACE", carried_species[0], 1]
        shed_tile = min(SHED_ACCESS_TILES,
                        key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
        return _rt_go(pos, shed_tile, ["PLACE", carried_species[0], 1])

    herd_target = META_COW_TARGET + META_SHEEP_TARGET
    structures = gs.my_structures()
    backlog = gs.shed.get("COW", 0) + gs.shed.get("SHEEP", 0)
    pipeline = _rt_pipeline(gs, "COW") + _rt_pipeline(gs, "SHEEP")
    need_build = len(structures) + len(gs.my_animals()) < herd_target

    # Build pastures ahead of demand so a fetch trip never dead-ends.
    if need_build and (not structures or backlog > 0):
        if tile is None:
            return ["BUILD_PASTURE"]
        empties = gs.empty_tiles()
        if empties:
            target = min(empties,
                         key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
            return _rt_go(pos, target, ["BUILD_PASTURE"])

    # Fetch the next animal only while a free pasture is reserved.
    if backlog > 0 and structures:
        species = "COW" if gs.shed.get("COW", 0) > 0 else "SHEEP"
        return _rt_shed_fetch(gs, pos, species, 1)

    help_out = _rt_field_help(gs, pos, claims)
    return help_out if help_out else ["PASS"]


def _rt_field_help(gs, pos, claims):
    """Idle herd crew: help harvest ripe crops instead of passing. The
    V2.00 diagnostic showed ripe waves outrunning the dedicated field
    crew; keepers/porters finishing their chores early join the pick.
    Carried goods ride along and auto-drop at day end. Returns None when
    there is nothing to help with."""
    tile = gs.tile_at(pos[0], pos[1])
    if isinstance(tile, dict) and tile.get("kind") == "PLANT" \
            and _rt_ripe(gs, tile):
        return ["HARVEST"]
    best_key, best = None, None
    for x, y, t in gs.iter_tiles():
        if (x, y) in claims["field"]:
            continue
        if isinstance(t, dict) and t.get("kind") == "PLANT" \
                and _rt_ripe(gs, t) and _rt_crop_deadline_ok(gs, t):
            key = abs(x - pos[0]) + abs(y - pos[1])
            if best_key is None or key < best_key:
                best_key, best = key, (x, y)
    if best:
        claims["field"].add(best)
        return [_rt_step_toward(pos, best)]
    return None


def _rt_drop_planned(gs, pos, inv, claims):
    """DROP when the carried load is worth a shed trip now. Wheat counts
    only when the bag is heavy or the day is ending (shed drop at day end
    overflows capacity and silently discards the surplus)."""
    if tuple(pos) not in SHED_ACCESS_TILES:
        return None
    value = sum(v for k, v in inv.items() if k != "WHEAT")
    wheat = inv.get("WHEAT", 0)
    if value >= 4 or wheat >= 8 or (wheat > 0 and gs.hour >= 20):
        return ["DROP"]
    return None


def _rt_field_unit(gs, pos, unit_index, mem, claims):
    inv = gs.inventories[unit_index] if unit_index < len(gs.inventories) else {}
    deadline_bank = (gs.day > META_LAST_DAY
                     or (gs.day == META_LAST_DAY and gs.hour >= META_BANK_HOUR))
    tile = gs.tile_at(pos[0], pos[1])

    # If we stand on a ripe plant, harvest first -- even while banking.
    # Carried goods survive the harvest; the shed trip happens next turn.
    if isinstance(tile, dict) and tile.get("kind") == "PLANT" \
            and _rt_ripe(gs, tile):
        return ["HARVEST"]

    # Deadline banking: carried goods only count once they reach the shed
    # (SELL commits from the shed). Mid-game we deliberately do NOT bank:
    # carried goods auto-drop into the shed at day end, so units keep
    # harvesting all day instead of shuttling. Only on the final day
    # must every load reach the shed before the season ends.
    carried = sum(inv.values())
    if carried > 0 and deadline_bank:
        if tuple(pos) in SHED_ACCESS_TILES:
            return ["DROP"]
        shed_tile = min(SHED_ACCESS_TILES,
                        key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
        return _rt_go(pos, shed_tile, ["DROP"])

    drop = _rt_drop_planned(gs, pos, inv, claims)
    if drop:
        return drop

    # Target scan FIRST: a dying/ripe plant elsewhere must outrank the
    # plantable tile underfoot (V2.00 seed-7 diagnostic: units stood on
    # empty tiles PLANTing while the ripe wave rotted a few tiles away).
    # Tiers: 0 ripe-with-season-value or water needed TODAY (the plant
    # dies at rollover when consecutive_unwatered is already 1) -- both
    # are same-day deadlines, tie-broken by distance; 1 water that can
    # wait a day; 2 over-season ripe leftovers; 3 planting; 4 weeds.
    plan_crop = _rt_plan_crop(gs)
    best_key, best, best_action = None, None, None
    for x, y, t in gs.iter_tiles():
        if (x, y) in claims["field"]:
            continue
        key, act = None, None
        if isinstance(t, dict) and t.get("kind") == "PLANT":
            if _rt_ripe(gs, t) and _rt_crop_deadline_ok(gs, t):
                key, act = (0, abs(x - pos[0]) + abs(y - pos[1])), ["HARVEST"]
            elif _rt_ripe(gs, t):
                key, act = (2, abs(x - pos[0]) + abs(y - pos[1])), ["HARVEST"]
            elif not t.get("watered_today") \
                    and _rt_crop_deadline_ok(gs, t):
                tier = 0 if _rt_dies_unwatered(t) else 1
                key, act = (tier, abs(x - pos[0]) + abs(y - pos[1])), ["WATER"]
        elif t is None and plan_crop and gs.seeds.get(plan_crop, 0) > 0:
            key, act = (3, abs(x - pos[0]) + abs(y - pos[1])), \
                ["PLANT", plan_crop]
        elif isinstance(t, dict) and t.get("kind") == "WEED":
            key, act = (4, abs(x - pos[0]) + abs(y - pos[1])), ["DIG"]
        if key is not None and (best_key is None or key < best_key):
            best_key, best, best_action = key, (x, y), act

    # Same-day deadlines are served wherever they are -- even if the tile
    # underfoot is plantable.
    if best_key is not None and best_key[0] <= 1:
        claims["field"].add(best)
        return _rt_go(pos, best, best_action)

    # No urgent target: use the tile underfoot.
    if isinstance(tile, dict) and tile.get("kind") == "WEED":
        return ["DIG"]
    if isinstance(tile, dict) and tile.get("kind") == "PLANT":
        if not tile.get("watered_today") and _rt_crop_deadline_ok(gs, tile):
            return ["WATER"]
    if tile is None:
        crop = _rt_plan_crop(gs)
        if crop and gs.seeds.get(crop, 0) > 0:
            return ["PLANT", crop]

    if best:
        claims["field"].add(best)
        return [_rt_step_toward(pos, best)]

    # Idle with a heavy bag: bank it.
    if carried >= 2:
        shed_tile = min(SHED_ACCESS_TILES,
                        key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))
        return _rt_go(pos, shed_tile, ["DROP"])
    return ["PASS"]


# ---------------------------------------------------------------------------
# Market
# ---------------------------------------------------------------------------
def _rt_sell_qty(prod, stock, inv_now, floor):
    stock = int(stock)
    qty = 0
    while qty < min(stock, META_SELL_CAP):
        if model_price(prod, inv_now + qty) < floor:
            break
        qty += 1
    return qty


def _rt_stall_mult(stalled_turns):
    """Relax the hold floor while a product sits unsold. Shed goods score
    zero after day 29 and the final days are a synchronized dump, so a
    bag sold at 40% of base today beats one force-sold near $1 on day
    28. The first day of stalling keeps the full floor (transient rival
    dumps do recover once the town eats into inventory), then relief
    grows linearly and bottoms at META_STALL_MIN."""
    return max(META_STALL_MIN,
               1.0 - stalled_turns / META_STALL_RELIEF_TURNS)


def _rt_track_stall(stall, prod, stock, had_order):
    """Book one turn of stall accounting for the hold-floor relief."""
    if stock <= 0 or had_order:
        stall[prod] = 0
    else:
        stall[prod] = stall.get(prod, 0) + 1


def _rt_opp_predicted(events, prod, day, hour):
    """Rhythm front-run: the rival dumped this product near the current
    hour of day within the last three days, so a repeat is expected in
    this window -- sell one turn before the price breaks."""
    ev = events.get(prod) or []
    if len(ev) < META_PRED_MIN_N:
        return False
    for d, h in ev:
        if 1 <= day - d <= 3 and abs(h - hour) <= META_PRED_WINDOW_HOUR:
            return True
    return False


def _rt_opp_surge(hist):
    """Stock-surge warning: the rival's net accumulation over the last
    META_SURGE_SPAN turns outruns their historical pace by
    META_SURGE_MULT -- a big dump is being banked, so get out at the
    dump floor while the price still holds."""
    if len(hist) < 2 * META_SURGE_SPAN:
        return False
    span = sum(hist[-META_SURGE_SPAN:])
    if span < META_SURGE_MIN:
        return False
    prior = hist[:-META_SURGE_SPAN]
    base = META_SURGE_SPAN * sum(prior) / len(prior)
    return span >= META_SURGE_MULT * max(base, 0.0)


def meta_market_orders(gs, mem):
    orders = []
    invest = []
    budget = gs.money
    day, hour = gs.day, gs.hour
    endgame = day >= META_DUMP_DAY
    shed = gs.shed

    def spend(cost):
        nonlocal budget
        budget -= cost

    # --- endgame: liquidation with the full harvest crew --------------------
    # Hands are wiped at every day rollover, so the crew must be re-hired
    # here too -- the V2.01 queue skipped hires on days 28-29 and the
    # last ripe waves plus the shed banking ran on the farmer alone.
    if endgame:
        # Late on the final day every slot goes to selling: a SELL only
        # moves goods that were in the shed when the order was decided
        # (last turn's observation), so one standing order per product
        # catches the loads dropped on the very last turns.
        hire_ok = day < META_LAST_DAY or gs.hour <= 12
        if hire_ok:
            shortfall = _rt_hire_target(gs) - len(gs.hand_positions)
            if shortfall > 0:
                batch = min(shortfall, 3, MAX_MARKET_ORDERS - len(orders))
                cost = sum(hire_cost(gs.hires_today + i)
                           for i in range(batch))
                if batch > 0 and budget >= cost:
                    orders += [["HIRE"] for _ in range(batch)]
                    spend(cost)
        for prod in PREMIUM + ("WHEAT", "EGG", "FERTILIZER"):
            orders.append(["SELL", prod, META_SELL_CAP])
        return orders[:MAX_MARKET_ORDERS]

    # --- 1. feed lock: wheat buy owns slot 0 whenever the herd needs it ----
    # Feed is the survival line: two unfed days and an animal escapes, so
    # buy whatever the remaining cash allows instead of holding a reserve.
    # Feeding stops on the last day: the production it unlocks lands on
    # the day-30 refresh, after the season (engine _daily_refresh_animals).
    herd = _rt_herd(gs)
    feed_need = herd * 2 - _rt_wheat_stock(gs)
    if feed_need > 0 and day < META_FEED_STOP_DAY:
        price = gs.prices.get("WHEAT", BASE_PRICES["WHEAT"])
        qty = min(feed_need, 8, max(0, budget - 30) // max(price, 1))
        if qty > 0:
            orders.append(["BUY_PRODUCT", "WHEAT", qty])
            spend(qty * price)

    # --- 2. labour: hands act from the turn AFTER hiring, so morning
    # hires still get most of the day. Hires take the slots right after
    # the feed lock -- the V2.00 queue parked them LAST (orders+hires+
    # invest) and the 10-slot cap truncated them on crowded turns, so the
    # crew stalled at 3-4 hands, harvest waves rotted, and fields sat
    # under-watered (seed-7 diagnostic, day 16: 0 hands on payroll).
    target_hands = _rt_hire_target(gs)
    hands = len(gs.hand_positions)
    shortfall = target_hands - hands
    if shortfall > 0 and hour <= 6:
        # 4-per-turn keeps ~half the queue free for the revenue sells
        # below; the hour<=6 window re-fills the crew over 2-3 mornings.
        batch = min(shortfall, 4, MAX_MARKET_ORDERS - len(orders))
        cost = sum(hire_cost(gs.hires_today + i) for i in range(batch))
        if batch > 0 and budget >= cost + 200:
            orders += [["HIRE"] for _ in range(batch)]
            spend(cost)

    # --- 3. land ramp: NE then SW, never SE --------------------------------
    owned = len(gs.unlocked_quadrants)
    if owned == 1 and day >= META_NE_DAY and budget >= 1000 + 500:
        invest.append(["BUY_LAND"])
        spend(1000)
    elif owned == 2 and day >= META_SW_DAY and budget >= 2000 + 500:
        invest.append(["BUY_LAND"])
        spend(2000)

    # --- 4. staged herd buys -------------------------------------------------
    def herd_target(species, goal, first_day, cadence, cost):
        if day < first_day:
            return 0
        return min(goal, 2 + 2 * ((day - first_day) // cadence))

    cow_goal = herd_target("COW", META_COW_TARGET, 1, 2, 400)
    if _rt_pipeline(gs, "COW") < cow_goal and budget >= 400 + 300 \
            and sum(shed.values()) < 90:
        invest.append(["BUY_ANIMAL", "COW", 1])
        spend(400)
    sheep_goal = herd_target("SHEEP", META_SHEEP_TARGET, 3, 3, 500)
    # Late pipeline sheep sit in the shed unsold (V2.02 diagnostic: one
    # SHEEP left at day end) -- animals cannot be sold, only products.
    if day <= META_SHEEP_CUTOFF and _rt_pipeline(gs, "SHEEP") < sheep_goal \
            and budget >= 500 + 300 and sum(shed.values()) < 90:
        invest.append(["BUY_ANIMAL", "SHEEP", 1])
        spend(500)

    # --- 5. seeds for the planting plan --------------------------------------
    # Seed buys stop when the crop can no longer ripen before day 29 --
    # late buys were 600 coins of unplanted seeds (V2.02 diagnostic).
    if day <= META_WHEAT_SEED_CUTOFF:
        # Refill the seed buffer ahead of each rotation; the top-up
        # target drops once a healthy buffer exists (V2.03 test:
        # 25-tile plan + deeper buffers spent 3000+ early coins for
        # negative return on seed 7 -- reverted to the 14-tile plan).
        wheat_keep = 6 if gs.seeds.get("WHEAT", 0) < 3 else 3
        gap = wheat_keep - gs.seeds.get("WHEAT", 0)
        if gap > 0 and budget >= gap * CROPS["WHEAT"]["seed"] + 200:
            invest.append(["BUY_SEED", "WHEAT", gap])
            spend(gap * CROPS["WHEAT"]["seed"])
    if day <= META_MELON_SEED_CUTOFF and _rt_plant_gap(gs, "MELON") > 0 \
            and gs.seeds.get("MELON", 0) < 2 and budget >= 80 + 300:
        invest.append(["BUY_SEED", "MELON", 2])
        spend(160)
    if day <= META_STRAWBERRY_CUTOFF and _rt_plant_gap(gs, "STRAWBERRY") > 0 \
            and gs.seeds.get("STRAWBERRY", 0) < 3 and budget >= 100 + 300:
        invest.append(["BUY_SEED", "STRAWBERRY", 2])
        spend(200)

    # --- 6. sells: premium lines first, front-run when the rival dumps ------
    # The V2.01 shed diagnostic showed the fixed hold floors freezing
    # sales for days (milk 141 stalled turns on seed 23, fertilizer 550+)
    # and every backlog landed in the day-28 synchronized dump. Hold floors
    # now relax with stall time so goods keep flowing off the shelf.
    dump = mem["dump"]
    stall = mem.setdefault("stall", {})
    # price history for the momentum floor (booked once per turn here)
    hist = mem.setdefault("price_hist", {})
    # online opponent model: booked dump events + accumulation pace
    events = mem.get("dump_events", {})
    inv_hist = mem.get("inv_hist", {})
    sells = []
    for prod in PREMIUM:
        stock = shed.get(prod, 0)
        if stock <= 0:
            _rt_track_stall(stall, prod, 0, True)
            hist.setdefault(prod, []).append(gs.prices.get(prod, 0))
            continue
        base = BASE_PRICES[prod]
        inv_now = gs.inventory.get(prod, MARKET_PARAMS[prod]["I0"])
        opp_trig = False
        if dump.get(prod):
            factor = META_FLOOR_DUMP         # rival dumping: get out now
        else:
            if META_OPPMODEL_ON:
                if _rt_opp_surge(inv_hist.get(prod, [])):
                    factor = META_FLOOR_DUMP  # hoarding surge: bail early
                    opp_trig = True
                elif _rt_opp_predicted(events, prod, day, hour):
                    factor = META_FLOOR_PRED  # rhythm hit: front-run it
                    opp_trig = True
            if not opp_trig:
                if _rt_town_wants(gs, prod):
                    factor = META_FLOOR_TOWN   # shop demand: push the line
                else:
                    factor = META_FLOOR_NORMAL  # normal flow selling
        h = hist.setdefault(prod, [])
        if META_MOMENTUM_ON and not dump.get(prod) and not opp_trig \
                and len(h) >= META_MOMENTUM_WINDOW:
            ref = h[-META_MOMENTUM_WINDOW]
            price_now = gs.prices.get(prod, 0)
            if ref > 0 and price_now > ref:
                factor = min(factor, META_FLOOR_BOOST)   # scarcity window
            elif ref > 0 and price_now < ref:
                factor = max(factor, META_FLOOR_RAISE)   # hold for recovery
        h.append(gs.prices.get(prod, 0))
        floor = max(1, int(factor * _rt_stall_mult(stall.get(prod, 0))
                           * base))
        qty = _rt_sell_qty(prod, stock, inv_now, floor)
        if META_PACE_ON and qty > 0 and day < META_DUMP_DAY:
            # spread the stock over the pacing horizon (never past the
            # dump day); ceil division keeps small stocks moving
            days_left = max(1, META_DUMP_DAY - day)
            horizon = max(1, min(days_left, META_PACE_HORIZON))
            qty = min(qty, max(1, -(-int(stock) // horizon)))
        if qty > 0:
            sells.append((0, prod, qty))         # 0: premium takes early slots
        _rt_track_stall(stall, prod, stock, qty > 0)
    # wheat: only the surplus above the feed reserve
    wheat_sell = shed.get("WHEAT", 0) - herd * 2
    if wheat_sell > 0:
        qty = _rt_sell_qty("WHEAT", wheat_sell,
                           gs.inventory.get("WHEAT", 10000),
                           max(1, int(META_FLOOR_WHEAT
                                      * _rt_stall_mult(stall.get("WHEAT", 0))
                                      * BASE_PRICES["WHEAT"])))
        if qty > 0:
            sells.append((1, "WHEAT", qty))
        _rt_track_stall(stall, "WHEAT", wheat_sell, qty > 0)
    fert_sell = shed.get("FERTILIZER", 0) - META_FERT_KEEP
    if fert_sell > 0:
        # Fertilizer has no town or rival demand: its price only ever
        # falls, so holding for the 0.8 floor was speculation that left
        # 30-45 bags on the shelf into the final dump. Sell steadily.
        qty = _rt_sell_qty("FERTILIZER", fert_sell,
                           gs.inventory.get("FERTILIZER", 10000),
                           max(1, int(META_FLOOR_FERT
                                      * _rt_stall_mult(
                                          stall.get("FERTILIZER", 0))
                                      * BASE_PRICES["FERTILIZER"])))
        if qty > 0:
            sells.append((1, "FERTILIZER", qty))
        _rt_track_stall(stall, "FERTILIZER", fert_sell, qty > 0)
    sells.sort()
    for _prio, prod, qty in sells:
        orders.append(["SELL", prod, qty])

    # --- 7. book this turn's sales for next turn's dump detection ---------
    sold_now = {}
    for order in orders:
        if order[0] == "SELL":
            sold_now[order[1]] = sold_now.get(order[1], 0) + order[2]
    mem["prev_sell"] = sold_now

    # Queue layout: feed lock -> labour -> revenue sells -> development.
    # Invest caps at 2 orders per turn so it never crowds out the ramp.
    return (orders + invest[:2])[:MAX_MARKET_ORDERS]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def meta_action(gs, mem):
    """Full action dict for one turn under the meta route.

    ``mem`` is the caller-owned cross-turn dict (strategy factory closure),
    so this module stays import-safe for the packaged single file.
    """
    claims = {"animal": set(), "field": set(), "shed": set()}
    _rt_begin_turn(gs, mem, claims)
    services, keepers = _rt_coord(gs, mem)
    last_day = gs.day >= META_LAST_DAY

    positions = [gs.farmer_pos] + list(gs.hand_positions)
    units_out = []
    # The animal crew grows with the shed backlog: bought animals wait in
    # the shed until a pasture is built and they are placed. The first
    # `keepers` crew members serve the placed herd; the rest are porters
    # running the build/fetch/place pipeline. Mid-game the porters fall
    # back to field work between trips (V2.02 behaviour); only in the
    # endgame, when the fields are winding down, carried animals also
    # count as backlog so the porter finishes the placement instead of
    # demoting and riding the animal around forever (V2.03 replay).
    pipeline = (_rt_pipeline(gs, "COW") + _rt_pipeline(gs, "SHEEP"))
    backlog = gs.shed.get("COW", 0) + gs.shed.get("SHEEP", 0)
    if gs.day >= META_DUMP_DAY:
        backlog += sum(inv.get("COW", 0) + inv.get("SHEEP", 0)
                       for inv in gs.inventories)
    crew_n = keepers
    if backlog > 0:
        crew_n = keepers + 1
    if backlog > 3:
        crew_n = keepers + 2
    # Final day: the whole crew banks the herd. The planting plan has
    # wound down (nothing ripens past the cutoffs), so field duty is
    # idle PASSing while yield rots on the animals -- V2.03 traces
    # showed 4 of 8 hands passing all day 29 with 5 unharvested yields.
    # Keepers serve harvest before fertilizer (service order), which is
    # the right last-day priority for everyone.
    if last_day:
        crew_n = max(0, len(positions) - 1)
    for i, pos in enumerate(positions):
        if last_day and i == 0:
            # Final day: the farmer banks the herd alongside the
            # keepers. The fields hold nothing ripe (planting stopped),
            # and leaving the farmer PASSing all 24 hours cost ~900
            # coins of unbanked yield (V2.03 trace: unit 1 died one
            # step from the shed carrying WOOL 4 + FERT 1).
            units_out.append(_rt_keeper_unit(gs, pos,
                                             gs.inventories[0]
                                             if gs.inventories else {},
                                             gs.tile_at(pos[0], pos[1]),
                                             services, claims))
            continue
        if 1 <= i <= crew_n and pipeline > 0:
            role = "keeper" if (last_day or i <= keepers) else "porter"
            units_out.append(_rt_animal_unit(gs, pos, i, services, mem,
                                             claims, role))
        else:
            units_out.append(_rt_field_unit(gs, pos, i, mem, claims))

    farmer = units_out[0]
    hands = units_out[1:]
    market = meta_market_orders(gs, mem)
    return {"farmer": farmer, "hands": hands, "market": market}
