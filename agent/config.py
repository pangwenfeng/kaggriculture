"""Game constants and strategy thresholds for the Kaggriculture agent.

Official constants are imported from kaggle_environments when available;
a hardcoded fallback keeps the module usable offline (and inside the
packaged single-file submission, where the import is stripped).
"""

# ---------------------------------------------------------------------------
# Official game constants (import with fallback)
# ---------------------------------------------------------------------------
try:
    from kaggle_environments.envs.kaggriculture.kaggriculture import (
        ANIMALS,
        CROPS,
        LAND_ORDER,
        LAND_PRICES,
        MARKET_PARAMS,
        PRODUCTS,
        SHOPS,
    )
except ImportError:  # offline / packaged fallback (measured from env 1.32.7)
    CROPS = {
        "WHEAT":      {"seed": 10,  "first_yield_day": 2,  "max_yield_day": 4,  "interval": 0, "max_yield": 6, "ongoing": False},
        "CARROT":     {"seed": 20,  "first_yield_day": 2,  "max_yield_day": 3,  "interval": 0, "max_yield": 4, "ongoing": False},
        "TOMATO":     {"seed": 50,  "first_yield_day": 8,  "max_yield_day": 8,  "interval": 1, "max_yield": 4, "ongoing": True},
        "STRAWBERRY": {"seed": 100, "first_yield_day": 10, "max_yield_day": 10, "interval": 2, "max_yield": 4, "ongoing": True},
        "MELON":      {"seed": 80,  "first_yield_day": 10, "max_yield_day": 12, "interval": 0, "max_yield": 6, "ongoing": False},
    }
    ANIMALS = {
        "GOOSE": {"cost": 300, "structure": "COOP",    "first_yield_day": 4, "interval": 1, "max_held": 4, "product": "EGG"},
        "COW":   {"cost": 400, "structure": "PASTURE", "first_yield_day": 8, "interval": 2, "max_held": 6, "product": "MILK"},
        "SHEEP": {"cost": 500, "structure": "PASTURE", "first_yield_day": 6, "interval": 3, "max_held": 6, "product": "WOOL"},
    }
    LAND_ORDER = ["NE", "SW", "SE"]
    LAND_PRICES = [1000, 2000, 4000]
    PRODUCTS = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON",
                "EGG", "MILK", "WOOL", "FERTILIZER"]
    SHOPS = {
        "BAKERY":          ["EGG", "WHEAT"],
        "PIZZA_SHOP":      ["MILK", "TOMATO", "WHEAT"],
        "BRUNCH_SPOT":     ["EGG", "WHEAT", "STRAWBERRY"],
        "YARN_STORE":      ["WOOL"],
        "ICE_CREAM_SHOP":  ["STRAWBERRY", "MILK", "WHEAT"],
        "PET_CAFE":        ["CARROT"],
        "SMOOTHIE_SHOP":   ["STRAWBERRY", "MILK"],
        "FARMERS_MARKET":  ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY"],
    }
    MARKET_PARAMS = {
        "WHEAT":      {"base": 25,  "I0": 10000, "T": 400, "below_func": "sqrt",   "below_target": 0.80, "above_func": "log",    "above_target": 0.20},
        "CARROT":     {"base": 35,  "I0": 10000, "T": 450, "below_func": "hinge",  "below_target": 1.00, "above_func": "sqrt",   "above_target": 0.70},
        "TOMATO":     {"base": 60,  "I0": 10000, "T": 200, "below_func": "hinge",  "below_target": 0.40, "above_func": "sqrt",   "above_target": 0.60},
        "STRAWBERRY": {"base": 120, "I0": 10000, "T": 100, "below_func": "sqrt",   "below_target": 0.70, "above_func": "linear", "above_target": 1.60},
        "MELON":      {"base": 250, "I0": 10000, "T": 300, "below_func": "log",    "below_target": 0.20, "above_func": "sq",     "above_target": 3.60},
        "EGG":        {"base": 50,  "I0": 10000, "T": 332, "below_func": "hinge",  "below_target": 0.40, "above_func": "log",    "above_target": 0.20},
        "MILK":       {"base": 160, "I0": 10000, "T": 122, "below_func": "sqrt",   "below_target": 0.60, "above_func": "linear", "above_target": 1.60},
        "WOOL":       {"base": 200, "I0": 10000, "T": 105, "below_func": "log",    "below_target": 0.20, "above_func": "sq",     "above_target": 3.20},
        "FERTILIZER": {"base": 100, "I0": 10000, "T": 200, "below_func": "linear", "below_target": 0.40, "above_func": "linear", "above_target": 0.40},
    }

# ---------------------------------------------------------------------------
# Fixed game rules (measured from kaggle_environments 1.32.7 source)
# ---------------------------------------------------------------------------
SEASON_DAYS = 30            # days in a season
TURNS_PER_DAY = 24          # turns per day (720 total)
STARTING_MONEY = 3000
MAX_MARKET_ORDERS = 10      # market orders per turn cap
SHED_CAPACITY = 100         # shed capacity (excludes seeds)
WEED_SPAWN_CHANCE = 0.005   # chance an empty tile grows a weed at day rollover

# BUILD_COOP / BUILD_PASTURE cost NO money (one farmer action on empty tile).
# Hiring: n-th hire of the day costs fib(n) coins: 1, 1, 2, 3, 5, 8, 13, ...
def hire_cost(n_already_today):
    a, b = 1, 1
    for _ in range(n_already_today):
        a, b = b, a + b
    return a

# On a 10x10 board the shed occupies the centre; these four tiles are the
# only positions where PICKUP / DROP work ("shed-adjacent").
SHED_ACCESS_TILES = [(4, 4), (5, 4), (4, 5), (5, 5)]

BASE_PRICES = {p: MARKET_PARAMS[p]["base"] for p in MARKET_PARAMS}

# ---------------------------------------------------------------------------
# Strategy thresholds (centralized for tuning; see PLAN.md / EXPERIENCE.md)
# ---------------------------------------------------------------------------
# Cash floor: never spend below this (buffer for feed/emergencies).
CASH_RESERVE = 300

# Selling: never sell more than this many units of one product per turn
# (adaptive caps in market.py tighten this further based on price impact).
DEFAULT_SELL_CAP = 5
# Hold product when price < base * HOLD_FLOOR (except endgame dump).
HOLD_FLOOR = 0.85
# Dump everything regardless of price from this day on (inventory is
# worthless after the season ends).
ENDGAME_DUMP_DAY = 27

# Land expansion: buy next quadrant when money >= price + reserve and the
# remaining season can pay it back (checked in planner.py).
LAND_BUY_RESERVE = 800
# Stop buying land from this day on: not enough season left to pay back.
LAND_BUY_HORIZON = 20

# Hires: one hand per this many plants (daily re-hire, fibonacci cost).
HIRE_PLANTS_PER_HAND = 5
MAX_HIRES_PER_DAY = 6

# Animals (milestone 4): first goose around this day if cash allows.
FIRST_GOOSE_DAY = 4
# Keep at least this many days of wheat feed per animal in shed+inventory.
FEED_BUFFER_DAYS = 2
# Geese pay back fastest (egg daily + 1 fertilizer/day per animal vs 1
# wheat feed): keep a small fixed flock tended by one dedicated hand.
ANIMAL_TARGET_COUNT = 2
# Don't buy animals below cost + this reserve (feed/setup buffer).
ANIMAL_CASH_RESERVE = 600
# Stop buying animals from this day on (payback needs ~3 net days).
ANIMAL_BUY_HORIZON = 24

# Fertilizer: buy at market when price <= base * factor and cash is ample.
FERT_BUY_FACTOR = 1.0

# Crop mix (planner.py): keep at least this fraction of planted tiles on
# fast crops (first_yield_day <= FAST_CROP_MAX_DAYS) so early cash flow
# never dries up while long-maturity value crops ripen.
FAST_CROP_MAX_DAYS = 3
# E4 sweep (720-step league vs melon_rush/wheat_loop): 0.0~0.2 best
# (~19.8k avg coins), 0.35 -> 18.8k, 0.5 -> 15.6k; keep a small floor so
# early cash flow never fully dries up.
FAST_CROP_MIN_RATIO = 0.2
