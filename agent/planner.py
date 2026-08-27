# -*- coding: utf-8 -*-
"""Crop planning: expected profit per tile-day under a harvest-time price.

Scores each crop from the live observation using the exact official price
curve evaluated at the supply that will exist when the crop lands on the
market (our standing plants + the opponent's visible ones). This is what
keeps us out of head-on melon wars: when both farms flood the same shallow
market the harvest-time price collapses, so the planner rotates into deep
markets the opponent ignores.
"""

import math

from agent.config import BASE_PRICES, CROPS, SEASON_DAYS, TURNS_PER_DAY
from agent.config import FAST_CROP_MAX_DAYS, FAST_CROP_MIN_RATIO
from agent.config import MARKET_PARAMS

PRICE_FLOOR = 1
HINGE_GAIN = 8.0  # official constant

# ---------------------------------------------------------------------------
# Exact official price model (shared with market.py)
# ---------------------------------------------------------------------------
def _shape(name, x, t=None):
    """Exact copy of kaggriculture._shape."""
    x = max(0.0, x)
    if name == "linear":
        return x
    if name == "sq":
        return x * x
    if name == "sqrt":
        return math.sqrt(x)
    if name == "log":
        return math.log(1.0 + x)
    if name == "log10":
        return math.log10(1.0 + x)
    if name == "hinge":
        if not t or t <= 0:
            return x
        u = x / t
        return u + HINGE_GAIN * max(0.0, u - 1.0) ** 2
    return x


def model_price(prod, inventory):
    """Exact replica of the official market_price() for a given inventory."""
    p = MARKET_PARAMS.get(prod)
    if p is None:
        return BASE_PRICES.get(prod, 0)
    base, i0, t = p["base"], p["I0"], p["T"]
    if inventory < i0:
        f = p["below_func"]
        amp = p["below_target"] * base / max(1e-9, _shape(f, t, t))
        price = base + amp * _shape(f, i0 - inventory, t)
    else:
        f = p["above_func"]
        amp = p["above_target"] * base / max(1e-9, _shape(f, t, t))
        price = base - amp * _shape(f, inventory - i0, t)
    return max(PRICE_FLOOR, int(round(price)))


# Days needed after planting before a crop pays back at all (plant day +
# first yield day); used for the season-cutoff check.
def season_days_left(gs):
    return SEASON_DAYS - gs.day


def _harvests(crop_info, days_left):
    """Number of productive harvests achievable if planted today."""
    if days_left < crop_info["first_yield_day"] + 1:
        return 0
    if not crop_info["ongoing"]:
        return 1
    span = days_left - crop_info["first_yield_day"]
    return max(0, span // max(1, crop_info["interval"]))


def expected_yield(crop):
    """Total units one tile yields across its full lifecycle."""
    return CROPS[crop]["max_yield"]


def opp_crop_counts(gs):
    """Opponent's visible plant counts per crop (opponent modelling)."""
    counts = {}
    for row in (gs.opp_farm.get("tiles") or []):
        for tile in row or []:
            if isinstance(tile, dict) and tile.get("kind") == "PLANT":
                crop = tile.get("crop")
                if crop:
                    counts[crop] = counts.get(crop, 0) + 1
    return counts


def impact_factor(gs, crop):
    """Legacy pressure indicator (0..1); kept for logging/tuning."""
    t = MARKET_PARAMS.get(crop, {}).get("T", 400)
    ours = gs.crop_counts().get(crop, 0)
    theirs = opp_crop_counts(gs).get(crop, 0)
    exposure = (ours + theirs) * expected_yield(crop)
    return 1.0 / (1.0 + exposure / max(1, t))


def crop_score(gs, crop):
    """Expected coins per tile-day at the harvest-time price.

    The price is evaluated on the official curve at today's standing supply
    (both farms), which is where our harvest will effectively land; this
    punishes crowded crops far more accurately than a soft penalty factor.
    Hard dodge: if the opponent alone already saturates half the market and
    we hold no standing plants of that crop, stay out entirely -- shallow
    markets (melon/strawberry) collapse for everyone once two farms share
    them, so we rotate into deep markets instead.
    """
    info = CROPS[crop]
    days_left = season_days_left(gs)
    harvests = _harvests(info, days_left)
    if harvests <= 0:
        return 0.0
    ours = gs.crop_counts().get(crop, 0)
    theirs = opp_crop_counts(gs).get(crop, 0)
    t = MARKET_PARAMS.get(crop, {}).get("T", 400)
    exposure = (ours + theirs) * expected_yield(crop)
    i0 = MARKET_PARAMS.get(crop, {}).get("I0", 10000)
    price = model_price(crop, i0 + exposure)
    total_units = min(info["max_yield"], harvests) if info["ongoing"] \
        else info["max_yield"]
    revenue = total_units * price - info["seed"]
    window = min(days_left, info["max_yield_day"]
                 + (harvests - 1) * max(1, info["interval"]) + 1)
    score = revenue / max(1, window)
    # Hard dodge: once the opponent alone saturates 30% of the market, stop
    # committing new tiles (standing plants still finish their lifecycle).
    if theirs * expected_yield(crop) >= 0.3 * t:
        score *= 0.15
    return score


def _need_fast(gs):
    """True while fast crops are under their minimum planted share."""
    counts = gs.crop_counts()
    total = sum(counts.values())
    if total == 0:
        return True
    fast = sum(n for c, n in counts.items()
               if CROPS[c]["first_yield_day"] <= FAST_CROP_MAX_DAYS)
    return fast / total < FAST_CROP_MIN_RATIO


def plant_choice(gs, held_seeds):
    """Which held seed goes into the ground next (mix-aware)."""
    if not held_seeds:
        return None
    if _need_fast(gs):
        fast_held = [c for c in held_seeds
                     if CROPS[c]["first_yield_day"] <= FAST_CROP_MAX_DAYS]
        if fast_held:
            held_seeds = fast_held
    return max(held_seeds, key=lambda c: crop_score(gs, c))


def best_crop(gs, min_margin=0.0):
    """Best-scored crop we can still afford and harvest in time.

    Mix constraint: while fast crops (early cash flow) are under
    FAST_CROP_MIN_RATIO of the planted tiles, only fast crops qualify.
    """
    need_fast = _need_fast(gs)
    best, best_score = None, min_margin
    for crop in CROPS:
        if need_fast and CROPS[crop]["first_yield_day"] > FAST_CROP_MAX_DAYS:
            continue
        if gs.money < CROPS[crop]["seed"]:
            continue
        s = crop_score(gs, crop)
        if s > best_score:
            best, best_score = crop, s
    return best


# ---------------------------------------------------------------------------
# Fertilizer economics
# ---------------------------------------------------------------------------
def remaining_yield_days(gs, tile):
    """Days this plant still accumulates yield (0 = spent)."""
    info = CROPS[tile["crop"]]
    age = gs.day - tile["planted_day"]
    if info["ongoing"]:
        span = info["interval"] * (info["max_yield"] - 1)
        return max(0, info["first_yield_day"] + span - age)
    return max(0, info["max_yield_day"] - age)


def should_fertilize(gs, tile, fert_price):
    """Fertilize only when the remaining window can pay for the bag.

    Official semantics: the bag doubles the per-day yield bonus for the
    next 3 watered days, so value = ~extra units over min(3, remaining
    window); require that upside to cover twice the bag price (safety
    margin against the coarse estimate).
    """
    window = min(3, remaining_yield_days(gs, tile))
    if window < 2:
        return False
    if tile.get("fertilized_until_day", -1) >= gs.day:
        return False  # bonus already active
    crop = tile["crop"]
    price = gs.prices.get(crop, BASE_PRICES.get(crop, 0))
    # Rough upside: the bonus roughly doubles the per-day accrual, i.e.
    # adds ~ total lifecycle yield spread across the bonus days.
    upside = window * expected_yield(crop) * price / 6.0
    return upside >= 2.0 * fert_price
