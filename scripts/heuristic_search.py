# -*- coding: utf-8 -*-
"""V2.04 heuristic parameter evolution: the train-experiment-optimize loop.

Differential evolution (DE/rand/1/bin) over the meta_route strategy
constants in agent/route.py. Training games are deterministic (fixed
seed vs "pass"), so fitness noise is ~0; a held-out seed set plus the
full league are the overfitting gates.

Each evaluated game also records a daily snapshot trajectory (money,
hands, crop mix, shed, carried) -- the train/test trajectories of the
optimization loop.

Usage:
    # baseline regression (must reproduce V2.03: 42943 / 53406)
    python scripts/heuristic_search.py --eval default --seeds 7,23

    # DE training round (writes round{N}_best.json + history + traj)
    python scripts/heuristic_search.py --search --round 1 --gens 15 \
        --pop 12 --seeds 3,7,11,23,31

    # held-out experiment on the evolved parameters
    python scripts/heuristic_search.py \
        --eval results/heuristic_search/round1_best.json --seeds 5,17,42

Workers run in spawn subprocesses (kaggle env isolation, same pattern
as experiments.py); constants are injected per candidate via setattr --
route.py resolves them by module-global name at call time.
"""

import argparse
import contextlib
import csv
import io
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "results", "heuristic_search")

# (name, kind, default, lo, hi). Defaults are the shipped V2.04 values
# (round-1 DE optimum); verify_defaults() hard-fails on drift.
PARAM_SPEC = [
    ("META_COW_TARGET", "int", 7, 6, 12),
    ("META_SHEEP_TARGET", "int", 5, 2, 6),
    ("META_WHEAT_TILES", "int", 11, 10, 20),
    ("META_STRAWBERRY_TILES", "int", 10, 6, 16),
    ("META_MELON_TILES", "int", 5, 2, 6),
    ("META_NE_DAY", "int", 2, 1, 4),
    ("META_SW_DAY", "int", 5, 4, 10),
    ("META_RAMP_D1", "int", 4, 0, 10),
    ("META_RAMP_D2", "int", 9, 0, 10),
    ("META_RAMP_D3", "int", 9, 0, 10),
    ("META_RAMP_D4", "int", 9, 0, 10),
    ("META_RAMP_D5", "int", 10, 0, 10),
    ("META_HIRE_TARGET", "int", 9, 8, 10),
    ("META_WHEAT_SEED_CUTOFF", "int", 23, 19, 25),
    ("META_STRAWBERRY_CUTOFF", "int", 12, 6, 12),
    ("META_MELON_CUTOFF", "int", 3, 1, 4),
    ("META_SHEEP_CUTOFF", "int", 10, 10, 18),
    ("META_DUMP_DAY", "int", 28, 26, 28),
    ("META_BANK_HOUR", "int", 13, 8, 16),
    ("META_SELL_CAP", "int", 9, 8, 12),
    ("META_FERT_KEEP", "int", 3, 0, 4),
    ("META_FLOOR_NORMAL", "float", 0.7094, 0.2, 0.95),
    ("META_FLOOR_TOWN", "float", 0.3362, 0.2, 0.95),
    ("META_FLOOR_DUMP", "float", 0.3095, 0.2, 0.95),
    ("META_FLOOR_WHEAT", "float", 0.7186, 0.2, 0.95),
    ("META_FLOOR_FERT", "float", 0.7883, 0.2, 0.95),
    ("META_STALL_RELIEF_TURNS", "float", 57.3527, 24.0, 96.0),
    ("META_STALL_MIN", "float", 0.382, 0.2, 0.5),
    # V2.05 market timing layer (sell pacing + price momentum floors)
    ("META_PACE_ON", "int", 1, 0, 1),
    ("META_PACE_HORIZON", "int", 4, 1, 10),
    ("META_MOMENTUM_ON", "int", 1, 0, 1),
    ("META_MOMENTUM_WINDOW", "int", 12, 4, 48),
    ("META_FLOOR_BOOST", "float", 0.45, 0.2, 0.95),
    ("META_FLOOR_RAISE", "float", 0.80, 0.2, 0.95),
    # V2.06 online opponent model (rhythm front-run + stock surge)
    ("META_OPPMODEL_ON", "int", 1, 0, 1),
    ("META_PRED_WINDOW_HOUR", "int", 2, 0, 6),
    ("META_PRED_MIN_N", "int", 1, 1, 5),
    ("META_FLOOR_PRED", "float", 0.35, 0.2, 0.95),
    ("META_SURGE_SPAN", "int", 8, 4, 24),
    ("META_SURGE_MULT", "float", 2.0, 1.0, 5.0),
    ("META_SURGE_MIN", "int", 12, 4, 40),
]

# One evolution parameter may drive several module attributes.
ALIASES = {
    "META_MELON_CUTOFF": ("META_MELON_CUTOFF", "META_MELON_SEED_CUTOFF"),
}

NAMES = [s[0] for s in PARAM_SPEC]
KINDS = [s[1] for s in PARAM_SPEC]
LO = np.array([s[3] for s in PARAM_SPEC], dtype=float)
HI = np.array([s[4] for s in PARAM_SPEC], dtype=float)
DEFAULT_X = np.array([s[2] for s in PARAM_SPEC], dtype=float)


def decode(x):
    """Continuous vector -> typed params dict (clipped to bounds)."""
    params = {}
    for i, (name, kind) in enumerate(zip(NAMES, KINDS)):
        v = float(np.clip(x[i], LO[i], HI[i]))
        params[name] = int(round(v)) if kind == "int" else round(v, 4)
    return params


def defaults_dict():
    return decode(DEFAULT_X)


# ---------------------------------------------------------------------------
# Subprocess worker
# ---------------------------------------------------------------------------
_W = {}


def _ensure_worker():
    if "mod" not in _W:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            from kaggle_environments import make
            import main_dev
            from agent import route
        _W.update(make=make, mod=main_dev, route=route)
    return _W


def _apply(route, params):
    for k, v in params.items():
        if k.startswith("META_RAMP_D"):
            continue
        for attr in ALIASES.get(k, (k,)):
            setattr(route, attr, v)
    # Ramp stays non-decreasing even when DE explores freely.
    ramp = {0: 0}
    prev = 0
    for d in range(1, 6):
        prev = max(prev, int(params["META_RAMP_D%d" % d]))
        ramp[d] = prev
    route.META_HIRE_RAMP = ramp


def _eval_game(task):
    params, seed, opp, tag = task
    w = _ensure_worker()
    _apply(w["route"], params)
    if hasattr(w["mod"], "_MEM"):
        w["mod"]._MEM.clear()

    snaps = []

    def wrapped(obs):
        act = w["mod"].agent(obs)
        if int(obs.get("hour", 0) or 0) == 12:
            farms = obs.get("farms") or []
            me = int(obs.get("player", 0) or 0)
            farm = farms[me] if me < len(farms) else {}
            priv = obs.get("private") or {}
            mix = {}
            for row in farm.get("tiles") or []:
                for t in row:
                    if isinstance(t, dict) and t.get("kind") == "PLANT":
                        mix[t["crop"]] = mix.get(t["crop"], 0) + 1
            shed = priv.get("shed") or {}
            invs = priv.get("inventories") or []
            snaps.append({
                "day": int(obs.get("day", 0) or 0),
                "money": int(farm.get("money", 0) or 0),
                "hands": len(farm.get("hands") or []),
                "crops": mix,
                "shed": int(sum((n or 0) for n in shed.values())),
                "carried": int(sum(sum((n or 0) for n in inv.values())
                                   for inv in invs
                                   if isinstance(inv, dict))),
            })
        return act

    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        env = w["make"]("kaggriculture",
                        configuration={"episodeSteps": 720}, debug=False)
        env.info["seed"] = seed
        env.run([wrapped, opp])

    final = env.steps[-1][0]
    ok = final.status == "DONE"
    return {"seed": seed, "opp": opp, "tag": tag,
            "money": float(final.reward) if ok else -1e9,
            "done": ok, "days": snaps}


# ---------------------------------------------------------------------------
# Evaluation + persistence
# ---------------------------------------------------------------------------
def evaluate(pool, params, seeds, opp, tag=""):
    tasks = [(params, s, opp, tag) for s in seeds]
    if pool is None:
        results = [_eval_game(t) for t in tasks]
    else:
        results = list(pool.map(_eval_game, tasks))
    fit = float(np.mean([r["money"] for r in results]))
    if any(not r["done"] for r in results):
        fit = -1e9
    return fit, results


def write_traj(path, tag, results):
    with open(path, "a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"tag": tag, "seed": r["seed"],
                                "opp": r["opp"], "money": r["money"],
                                "days": r["days"]}) + "\n")


def save_best(path, params, fit, gen, idx, round_n):
    blob = {"round": round_n, "gen": gen, "idx": idx,
            "fitness": fit, "params": params,
            "defaults": defaults_dict()}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=1)
    os.replace(tmp, path)


def print_table(params, fit=None):
    base = defaults_dict()
    print(f"{'param':<26}{'default':>10}{'candidate':>12}")
    for name in NAMES:
        mark = "" if params[name] == base[name] else " *"
        print(f"{name:<26}{str(base[name]):>10}"
              f"{str(params[name]) + mark:>12}")
    if fit is not None:
        print(f"fitness (mean coins): {fit:.1f}")


def parse_seeds(s):
    return [int(x) for x in s.split(",") if x.strip()]


def make_pool(workers, seeds):
    n = min(workers, len(seeds))
    if n <= 1:
        return None
    return ProcessPoolExecutor(max_workers=n,
                               mp_context=mp.get_context("spawn"))


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def de_search(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    rng = np.random.default_rng(args.round * 1000 + 1)
    n_dim = len(PARAM_SPEC)
    pop = rng.uniform(LO, HI, size=(args.pop, n_dim))
    pop[0] = DEFAULT_X                     # index 0 = shipped baseline
    fit = np.full(args.pop, np.nan)
    best_x, best_f, best_params = DEFAULT_X.copy(), -np.inf, None

    hist_path = os.path.join(OUT_DIR, f"round{args.round}_history.csv")
    best_path = os.path.join(OUT_DIR, f"round{args.round}_best.json")
    traj_path = os.path.join(OUT_DIR, f"round{args.round}_traj.jsonl")
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["gen", "idx", "fitness"])

    pool = make_pool(args.workers, seeds)
    t0 = time.time()
    n_games = 0
    try:
        for gen in range(args.gens):
            for i in range(args.pop):
                if gen == 0 and i == 0:
                    trial = DEFAULT_X.copy()
                else:
                    idxs = [j for j in range(args.pop) if j != i]
                    r1, r2, r3 = rng.choice(idxs, 3, replace=False)
                    mut = np.clip(pop[r1] + args.F * (pop[r2] - pop[r3]),
                                  LO, HI)
                    cross = rng.random(n_dim) < args.CR
                    if not cross.any():
                        cross[rng.integers(n_dim)] = True
                    trial = np.where(cross, mut, pop[i])
                params = decode(trial)
                f_val, results = evaluate(pool, params, seeds, args.opp,
                                          tag=f"r{args.round}g{gen}i{i}")
                n_games += len(seeds)
                with open(hist_path, "a", newline="") as f:
                    csv.writer(f).writerow([gen, i, f"{f_val:.1f}"])
                if np.isnan(fit[i]) or f_val >= fit[i]:
                    pop[i] = trial
                    fit[i] = f_val
                if f_val > best_f:
                    best_f = f_val
                    best_x = trial.copy()
                    best_params = params
                    save_best(best_path, params, best_f, gen, i, args.round)
                    write_traj(traj_path, f"r{args.round}g{gen}i{i}",
                               results)
                print(f"[r{args.round} g{gen:2d} i{i:2d}] fit={f_val:9.0f} "
                      f"best={best_f:9.0f}  ({time.time() - t0:6.0f}s, "
                      f"{n_games} games)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()

    print("=" * 70)
    print(f"round {args.round} done: best fitness {best_f:.0f} over "
          f"seeds {seeds} vs {args.opp}")
    if best_params:
        print_table(best_params)
    print(f"best -> {best_path}")


def eval_mode(args):
    if args.eval == "default":
        params = defaults_dict()
        tag = "default"
    else:
        with open(args.eval, encoding="utf-8") as f:
            blob = json.load(f)
        params = blob["params"]
        tag = os.path.splitext(os.path.basename(args.eval))[0]
    seeds = parse_seeds(args.seeds)
    pool = make_pool(args.workers, seeds)
    try:
        fit, results = evaluate(pool, params, seeds, args.opp, tag=tag)
    finally:
        if pool is not None:
            pool.shutdown()
    os.makedirs(OUT_DIR, exist_ok=True)
    write_traj(os.path.join(OUT_DIR, f"eval_{tag}_{args.opp}.jsonl"),
               tag, results)
    print(f"eval '{tag}' vs {args.opp}, seeds {seeds}")
    for r in results:
        flag = "" if r["done"] else "  [NOT DONE]"
        print(f"  seed {r['seed']}: {r['money']:.0f}{flag}")
    print(f"  mean: {fit:.0f}")
    print_table(params, fit)


def verify_defaults():
    """Hard fail if PARAM_SPEC defaults drift from route.py source."""
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        from agent import route
    base = defaults_dict()
    bad = []
    for name, kind, default, lo, hi in PARAM_SPEC:
        if name.startswith("META_RAMP_D"):
            continue
        for attr in ALIASES.get(name, (name,)):
            cur = getattr(route, attr)
            if cur != base[name]:
                bad.append((attr, cur, base[name]))
    ramp = getattr(route, "META_HIRE_RAMP", {})
    for d in range(1, 6):
        if ramp.get(d) != base[f"META_RAMP_D{d}"]:
            bad.append((f"META_HIRE_RAMP[{d}]", ramp.get(d),
                        base[f"META_RAMP_D{d}"]))
    if bad:
        raise SystemExit(f"PARAM_SPEC defaults drift from route.py: {bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true",
                    help="run a DE training round")
    ap.add_argument("--eval", default=None,
                    help="'default' or path to a *_best.json")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--seeds", default="3,7,11,23,31")
    ap.add_argument("--opp", default="pass")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--F", type=float, default=0.7)
    ap.add_argument("--CR", type=float, default=0.7)
    args = ap.parse_args()
    verify_defaults()
    if args.search:
        de_search(args)
    elif args.eval:
        eval_mode(args)
    else:
        ap.error("either --search or --eval is required")


if __name__ == "__main__":
    main()
