# -*- coding: utf-8 -*-
"""Observation -> fixed-length feature vector for the RL policy.

All features are clipped to [0, 1] (log/compression applied where the raw
range is unbounded). Order/width is frozen once a model is trained;
N_FEAT is asserted against the policy at load time.
"""

import math

import numpy as np

from agent.config import ANIMALS, BASE_PRICES, MARKET_PARAMS, SEASON_DAYS, SHOPS, TURNS_PER_DAY
from agent.state import parse
from rl.action_space import ANIMALS_ORDER, CROPS_ORDER, PRODUCTS_ORDER

N_FEAT = 68


def _log_norm(x, scale):
    """log1p compression into [0, 1]."""
    return math.log1p(max(0.0, float(x))) / math.log1p(scale)


def _shop_demand(unlocked_shops):
    """Set of products demanded by currently unlocked town shops."""
    demand = set()
    for shop in unlocked_shops:
        for item in SHOPS.get(shop, []):
            demand.add(item)
    return demand


def build_features(obs):
    """Return np.float32[N_FEAT] for one observation (dict or Struct)."""
    gs = parse(obs if isinstance(obs, dict) else dict(obs))
    f = np.zeros(N_FEAT, dtype=np.float32)
    i = 0

    # -- base (7) ---------------------------------------------------------
    total_turns = SEASON_DAYS * TURNS_PER_DAY
    elapsed = gs.day * TURNS_PER_DAY + gs.hour
    f[i:i + 7] = [
        _log_norm(gs.money, 30000),
        gs.day / SEASON_DAYS,
        gs.hour / TURNS_PER_DAY,
        elapsed / total_turns,
        min(gs.hires_today, 4) / 4.0,
        len(gs.unlocked_quadrants) / 4.0,
        _log_norm(gs.opp_farm.get("money", 0), 30000),
    ]
    i += 7

    # -- market per product (9 x 3) -----------------------------------------
    demand = _shop_demand(gs.unlocked_shops)
    for p in PRODUCTS_ORDER:
        base = BASE_PRICES.get(p, 1)
        price = gs.prices.get(p, base)
        inv = gs.inventory.get(p, 0)
        i0 = MARKET_PARAMS[p]["I0"] if p in MARKET_PARAMS else 10000
        f[i] = max(-1.0, min(1.0, (price - base) / base)) * 0.5 + 0.5
        f[i + 1] = _log_norm(inv, i0)
        f[i + 2] = 1.0 if p in demand else 0.0
        i += 3

    # -- crops (5 x 4) --------------------------------------------------------
    plants = gs.my_plants()
    for c in CROPS_ORDER:
        n_planted = sum(1 for _, _, t in plants if t["crop"] == c)
        n_ripe = sum(1 for _, _, t in plants
                     if t["crop"] == c and t.get("yield_units", 0) > 0)
        n_unwatered = sum(1 for _, _, t in plants
                          if t["crop"] == c and not t.get("watered_today"))
        f[i:i + 4] = [
            _log_norm(gs.seeds.get(c, 0), 10),
            n_planted / 20.0,
            n_ripe / 20.0,
            n_unwatered / 20.0,
        ]
        i += 4

    # -- animals & structures (6) ---------------------------------------------
    animals = gs.my_animals()
    structures = gs.my_structures()
    for a in ANIMALS_ORDER:
        f[i] = sum(1 for _, _, t in animals if t.get("animal") == a) / 8.0
        i += 1
    f[i] = sum(1 for _, _, t in structures if t.get("kind") == "COOP") / 4.0
    f[i + 1] = sum(1 for _, _, t in structures if t.get("kind") == "PASTURE") / 4.0
    f[i + 2] = min(sum(gs.shed.get(a, 0) for a in ANIMALS_ORDER), 4) / 4.0
    i += 3

    # -- inventory (6) -----------------------------------------------------------
    farmer_inv = gs.inventories[0] if gs.inventories else {}
    f[i:i + 6] = [
        gs.shed_total() / 100.0,
        _log_norm(gs.shed.get("WHEAT", 0), 100),
        _log_norm(gs.shed.get("FERTILIZER", 0), 100),
        gs.carried_inventory_total(0) / 20.0,
        _log_norm(farmer_inv.get("WHEAT", 0), 20),
        _log_norm(farmer_inv.get("FERTILIZER", 0), 20),
    ]
    i += 6

    # -- opponent (2) ----------------------------------------------------------------
    opp_quads = gs.opp_farm.get("unlocked_quadrants") or []
    f[i] = len(opp_quads) / 4.0
    f[i + 1] = 1.0 if gs.opp_farm.get("hands") else 0.0
    i += 2

    assert i == N_FEAT, f"feature layout drift: wrote {i}, expected {N_FEAT}"
    np.clip(f, 0.0, 1.0, out=f)
    return f
