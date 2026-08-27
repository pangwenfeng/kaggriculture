# -*- coding: utf-8 -*-
"""Market decisions: exact price model, marginal-revenue sell caps, endgame.

The official price curve is deterministic (base +/- amp * shape(inventory
offset)), so we can predict the post-sale price of every unit and sell only
while marginal revenue stays positive. Key rules exploited:

* Above I0 the curve falls with the shape of ``above_func`` (melon: sq),
  so heavy batches collapse the price of the batch itself.
* Sales that settle at $1 do NOT add to market inventory -- once the price
  bottoms out, drip-selling the remainder is free money in later turns.
* Below I0 (oversold market) prices rise; holding then pays.
"""

from agent.config import (
    BASE_PRICES,
    CASH_RESERVE,
    CROPS,
    ENDGAME_DUMP_DAY,
    FERT_BUY_FACTOR,
    HOLD_FLOOR,
    LAND_BUY_HORIZON,
    LAND_BUY_RESERVE,
    LAND_PRICES,
    HIRE_PLANTS_PER_HAND,
    MAX_HIRES_PER_DAY,
    MAX_MARKET_ORDERS,
    hire_cost,
)
from agent.planner import (
    PRICE_FLOOR,
    MARKET_PARAMS,
    best_crop,
    model_price,
)

# Larger batches once the season is over: price impact no longer matters.
ENDGAME_SELL_CAP = 25
# Keep at most this many fertilizer bags in flight (shed + carried).
MAX_FERT_STOCK = 4
# Stop buying fertilizer this many days before the dump window: the bag
# needs a yield window to pay back.
FERT_CUTOFF_DAYS = 4
# Never push a single order past this many units (curve is convex above
# I0, so marginal revenue turns negative long before big stocks clear).
HARD_SELL_CAP = 8
# Below this price sales stop feeding market inventory (official rule),
# so endgame dumps at the floor cost nothing (PRICE_FLOOR comes from
# agent.planner, an exact copy of the official constant).


def sell_quantity(gs, prod, stock, endgame):
    """Units to sell this turn: maximize revenue on the exact curve.

    Normal season: sell while marginal revenue (price of the next unit)
    stays above base * HOLD_FLOOR; hard-capped. Endgame: dump everything,
    capped per turn; once the price hits the floor, sales no longer move
    inventory, so later turns clear the rest for free.
    """
    stock = int(stock)
    if stock <= 0:
        return 0
    p = MARKET_PARAMS.get(prod)
    inv = int(gs.inventory.get(prod, p["I0"] if p else 10000))
    base = BASE_PRICES.get(prod, 0)
    if endgame:
        qty = min(stock, ENDGAME_SELL_CAP)
        while qty > 1 and model_price(prod, inv + qty - 1) <= PRICE_FLOOR:
            qty -= 1
        return qty
    floor_price = base * HOLD_FLOOR
    qty = 0
    while qty < min(stock, HARD_SELL_CAP):
        nxt = model_price(prod, inv + qty)
        if nxt < floor_price:
            break
        qty += 1
    return qty


def _fert_price(gs):
    return gs.prices.get("FERTILIZER", BASE_PRICES["FERTILIZER"])


def _seed_orders(gs, keep=1):
    """Restock seeds of the planner's favoured crop up to `keep` in hand."""
    orders = []
    crop = best_crop(gs)
    if crop is None and gs.money >= CROPS["WHEAT"]["seed"] + CASH_RESERVE:
        crop = "WHEAT"
    if crop is None:
        return orders
    have = gs.seeds.get(crop, 0)
    price = CROPS[crop]["seed"]
    while (have < keep and len(orders) < 2
           and gs.money >= price * (have + 1) + CASH_RESERVE):
        orders.append(["BUY_SEED", crop, 1])
        have += 1
    return orders


def _fert_order(gs):
    """One fertilizer buy when cheap enough and there is time to use it."""
    day = gs.day
    if (day >= ENDGAME_DUMP_DAY or gs.fertilizer_stock() >= MAX_FERT_STOCK
            or day > ENDGAME_DUMP_DAY - FERT_CUTOFF_DAYS):
        return []
    fert_price = _fert_price(gs)
    if (fert_price <= BASE_PRICES["FERTILIZER"] * FERT_BUY_FACTOR
            and gs.money >= fert_price + CASH_RESERVE):
        return [["BUY_PRODUCT", "FERTILIZER", 1]]
    return []


def _sell_orders(gs):
    """Per-product quantities from the marginal-revenue model; most valuable
    products ordered first so they claim the limited order slots."""
    endgame = gs.day >= ENDGAME_DUMP_DAY
    sells = []
    for prod, stock in gs.shed.items():
        if stock <= 0 or prod == "FERTILIZER":
            continue
        qty = sell_quantity(gs, prod, stock, endgame)
        if qty <= 0:
            continue
        price = gs.prices.get(prod, 0)
        sells.append((price, prod, qty))
    sells.sort(reverse=True)
    return [["SELL", prod, qty] for _price, prod, qty in sells]


def market_orders(gs):
    """Order list for this turn (<= MAX_MARKET_ORDERS entries)."""
    orders = []
    orders += _seed_orders(gs, keep=1)
    orders += _fert_order(gs)
    orders += _sell_orders(gs)
    return orders[:MAX_MARKET_ORDERS]


def expansion_market_orders(gs):
    """M3 variant: land + hires on top of the standard flow.

    Hiring is nearly free (fibonacci daily costs) and hands vanish nightly,
    so we re-hire every day while there are plants to tend. Land buys come
    first because quadrants unlock sequentially and pay back over many days.
    """
    orders = []
    day = gs.day

    # 1. Buy the next quadrant while the season can still pay it back.
    n_owned = len(gs.unlocked_quadrants)
    if n_owned < 4 and day <= LAND_BUY_HORIZON:
        price = LAND_PRICES[n_owned - 1]
        if gs.money >= price + LAND_BUY_RESERVE:
            orders.append(["BUY_LAND"])

    # 2. Hire up to plant-driven capacity; keep a standing crew of 2 while
    #    any land work exists (hires are fibonacci-cheap and vanish nightly).
    plants = len(gs.my_plants())
    target_hands = min(MAX_HIRES_PER_DAY,
                       max(2 if gs.my_plants() or gs.seeds else 0,
                           plants // HIRE_PLANTS_PER_HAND))
    if day >= ENDGAME_DUMP_DAY - 1:
        target_hands = 0
    hands = len(gs.hand_positions)
    if target_hands > hands:
        cost = sum(hire_cost(gs.hires_today + i)
                   for i in range(target_hands - hands))
        if gs.money >= cost + CASH_RESERVE:
            orders.append(["HIRE"])

    # 3. Standard flow with a deeper seed buffer (multiple planters).
    orders += _seed_orders(gs, keep=3)
    orders += _fert_order(gs)
    orders += _sell_orders(gs)
    return orders[:MAX_MARKET_ORDERS]
