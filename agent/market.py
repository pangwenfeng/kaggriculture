# -*- coding: utf-8 -*-
"""Market decisions: hold/sell thresholds, batch caps, endgame dump.

Selling is deliberately throttled (per-product per-turn cap) so our own
volume never crashes the inventory-driven price curve; the hold floor keeps
cheap windows for later, and everything is dumped unconditionally once the
season is effectively over.
"""

from agent.config import (
    BASE_PRICES,
    CASH_RESERVE,
    CROPS,
    DEFAULT_SELL_CAP,
    ENDGAME_DUMP_DAY,
    FERT_BUY_FACTOR,
    HOLD_FLOOR,
    MAX_MARKET_ORDERS,
)
from agent import planner

# Larger batches once the season is over: price impact no longer matters.
ENDGAME_SELL_CAP = 25
# Keep at most this many fertilizer bags in flight (shed + carried).
MAX_FERT_STOCK = 4
# Stop buying fertilizer this many days before the dump window: the bag
# needs a yield window to pay back.
FERT_CUTOFF_DAYS = 4


def _fert_price(gs):
    return gs.prices.get("FERTILIZER", BASE_PRICES["FERTILIZER"])


def market_orders(gs):
    """Order list for this turn (<= MAX_MARKET_ORDERS entries)."""
    orders = []
    day = gs.day
    endgame = day >= ENDGAME_DUMP_DAY

    # 1. Restock the seed of whichever crop the planner currently favours.
    crop = planner.best_crop(gs)
    if crop is None and gs.money >= CROPS["WHEAT"]["seed"] + CASH_RESERVE:
        crop = "WHEAT"
    if crop and gs.seeds.get(crop, 0) == 0:
        orders.append(["BUY_SEED", crop, 1])

    # 2. Buy fertilizer while it is cheap enough and there is time to use it.
    fert_price = _fert_price(gs)
    fert_stock = gs.fertilizer_stock()
    if (not endgame and fert_stock < MAX_FERT_STOCK
            and day <= ENDGAME_DUMP_DAY - FERT_CUTOFF_DAYS
            and fert_price <= BASE_PRICES["FERTILIZER"] * FERT_BUY_FACTOR
            and gs.money >= fert_price + CASH_RESERVE):
        orders.append(["BUY_PRODUCT", "FERTILIZER", 1])

    # 3. Sell: capped batches, expensive products first; hold while the
    #    price sits under the floor (unless dumping for endgame).
    sells = []
    for prod, stock in gs.shed.items():
        if stock <= 0 or prod == "FERTILIZER":
            continue
        price = gs.prices.get(prod, 0)
        base = BASE_PRICES.get(prod, price)
        if endgame or price >= base * HOLD_FLOOR:
            cap = ENDGAME_SELL_CAP if endgame else DEFAULT_SELL_CAP
            sells.append((price, prod, min(int(stock), cap)))
    sells.sort(reverse=True)
    for _price, prod, qty in sells:
        if len(orders) >= MAX_MARKET_ORDERS:
            break
        orders.append(["SELL", prod, qty])
    return orders
