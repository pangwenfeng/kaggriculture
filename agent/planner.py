# -*- coding: utf-8 -*-
"""Crop planning: expected profit per tile-day with a market-impact penalty.

Scores each crop from the live observation (current market price, our own
planting exposure, market depth) so the farmer can rotate into the best
value crop instead of a fixed choice. The market-impact penalty discounts
crops we already flood the market with (shallow-depth products like
strawberry crash fastest).
"""

from agent.config import BASE_PRICES, CROPS, SEASON_DAYS, TURNS_PER_DAY
from agent.config import FAST_CROP_MAX_DAYS, FAST_CROP_MIN_RATIO
from agent.config import MARKET_PARAMS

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


def impact_factor(gs, crop):
    """1.0 = no self-imposed price pressure; shrinks toward 0 as our
    standing plants approach the product's market depth T."""
    t = MARKET_PARAMS.get(crop, {}).get("T", 400)
    exposure = gs.crop_counts().get(crop, 0) * expected_yield(crop)
    return 1.0 / (1.0 + exposure / max(1, t))


def crop_score(gs, crop):
    """Expected coins per tile-day, discounted by market impact.

    Uses the live market price so the score adapts as the market moves.
    """
    info = CROPS[crop]
    days_left = season_days_left(gs)
    harvests = _harvests(info, days_left)
    if harvests <= 0:
        return 0.0
    price = gs.prices.get(crop, BASE_PRICES.get(crop, 0))
    total_units = min(info["max_yield"], harvests) if info["ongoing"] \
        else info["max_yield"]
    revenue = total_units * price - info["seed"]
    window = min(days_left, info["max_yield_day"]
                 + (harvests - 1) * max(1, info["interval"]) + 1)
    score = revenue / max(1, window)
    return score * impact_factor(gs, crop)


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
