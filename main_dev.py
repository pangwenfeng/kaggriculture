"""Agent entry point for Kaggriculture.

Orchestrates: state parsing -> market decisions -> task assignment ->
action assembly. Two decision layers are available:

1. RL policy (rl/policy_np.py): a small MLP trained with PPO emits macro
   actions; rl/executor.py expands them into raw game actions. Requires
   rl/rl_weights.json (exported numpy weights).
2. Heuristic skeleton (below): the M1 wheat loop, kept as fallback.

agent(obs) never raises: any failure degrades to the heuristic layer, and
a heuristic failure degrades to PASS.

Lives at the repository top level because the competition requires a
root-level main.py defining agent(obs); strategy modules stay in agent/.
"""

import os

from agent.config import CROPS, DEFAULT_SELL_CAP
from agent.state import parse

# Cross-turn memory (reset at the start of every episode).
_MEM = {}

# RL wiring: lazily loaded once; None means "fall back to heuristic".
# Disabled on the m2-strategy-search branch: this line of work screens
# heuristic strategies via simulator experiments first (see
# PLAN-EXPERIMENTS.md); the RL deliverable stays on main as reference.
USE_RL = False
_RL = None  # (policy, build_features, execute) or None
_RL_TRIED = False
# build_submission.py replaces this with the exported weights JSON text so
# the packaged agent stays a single self-contained file.
_EMBEDDED_WEIGHTS = None


def _load_rl():
    """Try to load the exported numpy policy; return None on any failure."""
    global _RL, _RL_TRIED
    if _RL_TRIED:
        return _RL
    _RL_TRIED = True
    if not USE_RL:
        return None
    try:
        from rl.executor import execute
        from rl.features import build_features
        from rl.policy_np import NumpyPolicy
        if _EMBEDDED_WEIGHTS:
            _RL = (NumpyPolicy.from_json_text(_EMBEDDED_WEIGHTS),
                   build_features, execute)
            return _RL
        weights = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "rl", "rl_weights.json")
        if not os.path.exists(weights):
            return None
        _RL = (NumpyPolicy(weights), build_features, execute)
    except Exception:
        _RL = None
    return _RL


def _rl_action(obs, gs):
    """Macro policy -> raw action dict, or None to fall back."""
    loaded = _load_rl()
    if loaded is None:
        return None
    policy, build_features, execute = loaded
    macro = policy.act(build_features(obs))
    action, _meta = execute(gs, macro)
    return action


def _reset():
    _MEM.clear()


def _step_toward(pos, target):
    """One grid step from pos toward target (Manhattan)."""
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


def _market_orders(gs):
    """Skeleton market logic: keep wheat seeds stocked, sell shed wheat
    in capped batches (never dump the whole stock in one order)."""
    orders = []
    if gs.seeds.get("WHEAT", 0) == 0 and gs.money >= CROPS["WHEAT"]["seed"]:
        orders.append(["BUY_SEED", "WHEAT", 1])
    wheat_in_shed = gs.shed.get("WHEAT", 0)
    if wheat_in_shed > 0:
        orders.append(["SELL", "WHEAT", min(wheat_in_shed, DEFAULT_SELL_CAP)])
    return orders


def _farmer_action(gs):
    """Skeleton farmer logic: plant -> water -> harvest wheat, else move."""
    fx, fy = gs.farmer_pos
    tile = gs.tile_at(fx, fy)

    if tile is None and gs.seeds.get("WHEAT", 0) > 0:
        return ["PLANT", "WHEAT"]

    if isinstance(tile, dict) and tile.get("kind") == "PLANT":
        if tile.get("yield_units", 0) > 0 and \
                gs.day - tile["planted_day"] >= CROPS[tile["crop"]]["first_yield_day"]:
            return ["HARVEST"]
        if not tile.get("watered_today"):
            return ["WATER"]

    # Walk toward the most urgent tile: unwatered plant > ripe plant > empty.
    target = None
    best_key = None
    for x, y, t in gs.iter_tiles():
        if t is None:
            if gs.seeds.get("WHEAT", 0) > 0:
                key = (2, abs(x - fx) + abs(y - fy))
            else:
                continue
        elif isinstance(t, dict) and t.get("kind") == "PLANT":
            ripe = t.get("yield_units", 0) > 0 and \
                gs.day - t["planted_day"] >= CROPS[t["crop"]]["first_yield_day"]
            if not t.get("watered_today"):
                key = (0, abs(x - fx) + abs(y - fy))
            elif ripe:
                key = (1, abs(x - fx) + abs(y - fy))
            else:
                continue
        else:
            continue
        if best_key is None or key < best_key:
            best_key = key
            target = (x, y)

    if target:
        step = _step_toward((fx, fy), target)
        if step:
            return [step]
    return ["PASS"]


def agent(obs):
    """Competition entry point. Must never raise."""
    try:
        if isinstance(obs, dict) and obs.get("day", 1) == 0 and obs.get("hour", 1) == 0:
            _reset()
        gs = parse(obs)
        rl_action = None
        try:
            rl_action = _rl_action(obs, gs)
        except Exception:
            rl_action = None
        if rl_action is not None:
            return rl_action
        return {
            "farmer": _farmer_action(gs),
            "hands": [],
            "market": _market_orders(gs),
        }
    except Exception:
        # A crash fails the validation episode; PASS is always safe.
        return {"farmer": ["PASS"], "hands": [], "market": []}
