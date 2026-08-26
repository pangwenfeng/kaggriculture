# -*- coding: utf-8 -*-
"""League-style experiment runner over the official Kaggriculture simulator.

Screens strategy-pool entries (agent/strategies.py) against each other and
against kaggle_environments built-ins, ranking them by win rate / Elo /
average coin margin. The official simulator is the only ground truth --
no re-implemented rules.

Usage:
    # smoke league: pool strategies + random, 1 game per ordered pair
    python scripts/experiments.py --pool wheat_loop,melon_rush,random --games 1

    # full round robin over the whole pool, 3 games per ordered pair
    python scripts/experiments.py --games 3

Per-game rows are appended to results/league_*.csv (gitignored); a summary
leaderboard is printed at the end.
"""

import argparse
import contextlib
import csv
import io
import itertools
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# kaggle_environments prints OpenSpiel noise on import; swallow it.
with contextlib.redirect_stdout(io.StringIO()), \
        contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
    from agent.strategies import STRATEGIES

BUILTINS = {"random", "starter", "pass"}


def resolve(name):
    """Name -> agent callable, or a built-in string for env.run()."""
    if name in STRATEGIES:
        return STRATEGIES[name]
    if name in BUILTINS:
        return name
    raise SystemExit(f"unknown strategy '{name}'; pool={sorted(STRATEGIES)} "
                     f"builtins={sorted(BUILTINS)}")


def run_pair(a, b, steps):
    """One official-simulator game; returns (r0, r1, status_ok)."""
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        env = make("kaggriculture", configuration={"episodeSteps": steps},
                   debug=False)
        env.run([a, b])
    final = env.steps[-1]
    st_ok = final[0].status == "DONE" and final[1].status == "DONE"
    return final[0].reward, final[1].reward, st_ok


def elo_update(ra, rb, sa, k=32.0):
    """Standard Elo update; sa = score of a (1 win / 0.5 draw / 0 loss)."""
    ea = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
    return ra + k * (sa - ea), rb + k * ((1.0 - sa) - (1.0 - ea))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=None,
                    help="comma-separated strategy names "
                         "(default: whole registry + random)")
    ap.add_argument("--games", type=int, default=2,
                    help="games per ordered pair")
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--out", default=None, help="csv path (default auto)")
    args = ap.parse_args()

    if args.pool:
        names = [s.strip() for s in args.pool.split(",") if s.strip()]
    else:
        names = sorted(STRATEGIES) + ["random"]
    actors = {n: resolve(n) for n in names}

    out_path = args.out or os.path.join(
        ROOT, "results", f"league_{datetime.now():%Y%m%d_%H%M%S}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    stats = {n: {"wins": 0, "games": 0, "coins": 0.0, "margin": 0.0}
             for n in names}
    ratings = {n: 1500.0 for n in names}
    rows = []

    pairs = list(itertools.permutations(names, 2))
    total = len(pairs) * args.games
    print(f"league: {len(names)} strategies, {len(pairs)} ordered pairs, "
          f"{args.games} games each -> {total} games, {args.steps} steps",
          flush=True)

    gi = 0
    for a_name, b_name in pairs:
        for g in range(args.games):
            gi += 1
            t0 = time.time()
            r0, r1, ok = run_pair(actors[a_name], actors[b_name], args.steps)
            dt = time.time() - t0
            if not ok:
                print(f"[{gi}/{total}] {a_name} vs {b_name}: ABNORMAL "
                      f"({r0:.0f}/{r1:.0f}) counted as loss", flush=True)
                r0, r1 = -1e9, 1e9
            sa = 1.0 if r0 > r1 else (0.5 if r0 == r1 else 0.0)
            ratings[a_name], ratings[b_name] = elo_update(
                ratings[a_name], ratings[b_name], sa)
            for n, r, opp in ((a_name, r0, r1), (b_name, r1, r0)):
                s = stats[n]
                s["games"] += 1
                s["coins"] += r
                s["margin"] += r - opp
                if r > opp:
                    s["wins"] += 1
            rows.append([a_name, b_name, f"{r0:.0f}", f"{r1:.0f}",
                         f"{sa:.1f}", f"{dt:.1f}"])
            print(f"[{gi}/{total}] {a_name} vs {b_name}: {r0:.0f} / {r1:.0f} "
                  f"({dt:.1f}s)", flush=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "coins_a", "coins_b", "score_a", "seconds"])
        w.writerows(rows)

    print("=" * 78)
    print(f"{'strategy':<18}{'win%':>7}{'W/G':>8}{'elo':>8}"
          f"{'avg coins':>11}{'avg margin':>12}")
    for n in sorted(names, key=lambda x: (-ratings[x],
                                          -stats[x]["wins"])):
        s = stats[n]
        g = max(1, s["games"])
        print(f"{n:<18}{100 * s['wins'] / g:>6.1f}%"
              f"{s['wins']:>4}/{s['games']:<3}{ratings[n]:>8.0f}"
              f"{s['coins'] / g:>11.0f}{s['margin'] / g:>12.0f}")
    print("=" * 78)
    print(f"detail rows -> {out_path}")


if __name__ == "__main__":
    main()
