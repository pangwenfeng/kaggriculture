# -*- coding: utf-8 -*-
"""Macro action space definition and decoding.

The RL policy outputs a flat MultiDiscrete action vector; the executor
(rl/executor.py) expands it into the game's primitive action dict.
Layout is shared between training (SB3) and submission (policy_np.py),
so keep the order/width frozen once a model is trained.
"""

# Stable iteration orders (frozen: model weights depend on them).
CROPS_ORDER = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON"]
PRODUCTS_ORDER = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON",
                  "EGG", "MILK", "WOOL", "FERTILIZER"]
ANIMALS_ORDER = ["GOOSE", "COW", "SHEEP"]

# -- farmer macro actions ----------------------------------------------------
FARM_MAINTAIN = 0    # tend the most urgent tile (water/harvest/feed/collect)
FARM_PLANT = 1       # plant CROPS_ORDER[crop] on the nearest empty tile
FARM_DEPOSIT = 2     # walk to shed and DROP carried inventory
FARM_PREP_FEED = 3   # PICKUP wheat at the shed (for feeding animals)
FARM_PREP_FERT = 4   # PICKUP fertilizer at the shed
FARM_CLEAR_WEED = 5  # DIG the nearest weed
N_FARM_MACRO = 6

N_CROP = len(CROPS_ORDER)

# -- per-product sell levels ---------------------------------------------------
SELL_HOLD = 0
SELL_SMALL = 1       # sell up to SELL_SMALL_CAP units this turn
SELL_BIG = 2         # sell up to SELL_BIG_CAP units this turn
N_SELL_LEVEL = 3
SELL_SMALL_CAP = 2
SELL_BIG_CAP = 5

# -- ops heads -----------------------------------------------------------------
N_BUILD = 3          # NONE / COOP / PASTURE (applied only when farmer idle)
BUILD_NONE, BUILD_COOP, BUILD_PASTURE = 0, 1, 2
N_ANIMAL = 4         # NONE / GOOSE / COW / SHEEP
ANIMAL_NONE = 0

# Indices into the flat MultiDiscrete vector.
IDX_FARM_MACRO = 0
IDX_CROP = 1
IDX_SELL_START = 2                              # 9 consecutive dims
IDX_SELL_END = IDX_SELL_START + len(PRODUCTS_ORDER)
IDX_HIRE = IDX_SELL_END
IDX_BUY_LAND = IDX_HIRE + 1
IDX_BUILD = IDX_BUY_LAND + 1
IDX_ANIMAL = IDX_BUILD + 1
N_DIMS = IDX_ANIMAL + 1

NVEC = ([N_FARM_MACRO, N_CROP]
        + [N_SELL_LEVEL] * len(PRODUCTS_ORDER)
        + [2, 2, N_BUILD, N_ANIMAL])


def sell_index(product):
    """Flat-vector index of the sell head for `product`."""
    return IDX_SELL_START + PRODUCTS_ORDER.index(product)
