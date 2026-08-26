# -*- coding: utf-8 -*-
"""Heuristic macro policies used as baselines inside the RL wrapper.

`heuristic_action` mirrors the M1 skeleton (single-farmer wheat loop) so
the RL policy has a same-pipeline reference to beat.
"""

import numpy as np

from agent.state import parse
from rl.action_space import (
    FARM_MAINTAIN,
    FARM_PLANT,
    IDX_CROP,
    IDX_FARM_MACRO,
    N_DIMS,
    SELL_BIG,
    sell_index,
)


def heuristic_action(obs):
    """Wheat-loop macro action for one raw observation."""
    gs = parse(obs if isinstance(obs, dict) else dict(obs))
    a = np.zeros(N_DIMS, dtype=np.int64)

    # Sell shed wheat in capped batches (SELL_BIG = up to 5/turn, same as
    # the M1 skeleton's DEFAULT_SELL_CAP).
    if gs.shed.get("WHEAT", 0) > 0:
        a[sell_index("WHEAT")] = SELL_BIG

    # Only unwatered plants are truly urgent: yield_units > 0 alone does not
    # demand attention (the executor harvests ripe plants on its own), so
    # ignoring it keeps the farmer free to plant more wheat in parallel.
    urgent = any(not t.get("watered_today") for _, _, t in gs.my_plants())
    if not urgent and gs.empty_tiles():
        # Executor auto-buys the seed when we have none.
        a[IDX_FARM_MACRO] = FARM_PLANT
        a[IDX_CROP] = 0  # WHEAT
    else:
        a[IDX_FARM_MACRO] = FARM_MAINTAIN
    return a


def random_macro_action(rng):
    """Uniform random macro action (sanity floor)."""
    from rl.action_space import NVEC
    return np.array([rng.integers(n) for n in NVEC], dtype=np.int64)
