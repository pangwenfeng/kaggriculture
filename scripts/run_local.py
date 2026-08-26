"""Local evaluation harness.

Usage:
    python scripts/run_local.py                    # 3 games vs random
    python scripts/run_local.py --opponent starter --games 3
    python scripts/run_local.py --opponent self    # validation-episode style

Runs our agent (agent/main.py) against a built-in baseline and reports
final coins, win/loss tally and average reward.
"""

import argparse
import contextlib
import io
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Top-level main.py imports its strategy modules as the `agent` package,
# so put the repo root (not agent/) on sys.path.
sys.path.insert(0, ROOT)

# kaggle_environments prints OpenSpiel noise on import; swallow it.
with contextlib.redirect_stdout(io.StringIO()), \
        contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
    import main as agent_module


def run_game(opp, steps=720):
    # kaggle_environments may print OpenSpiel noise during make()/run().
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        env = make("kaggriculture", configuration={"episodeSteps": steps},
                   debug=False)
        if opp == "self":
            env.run([agent_module.agent, agent_module.agent])
        else:
            env.run([agent_module.agent, opp])
    final = env.steps[-1]
    r0, r1 = final[0].reward, final[1].reward
    st0, st1 = final[0].status, final[1].status
    return r0, r1, st0, st1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="random",
                    choices=["random", "starter", "pass", "self"])
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--steps", type=int, default=720)
    args = ap.parse_args()

    wins = draws = losses = 0
    total = 0.0
    for i in range(args.games):
        t0 = time.time()
        r0, r1, st0, st1 = run_game(args.opponent, args.steps)
        dt = time.time() - t0
        total += r0
        if st0 != "DONE" or st1 != "DONE":
            print(f"game {i + 1}: ABNORMAL status={st0}/{st1} reward={r0}/{r1}")
            losses += 1
            continue
        if r0 > r1:
            wins += 1
        elif r0 < r1:
            losses += 1
        else:
            draws += 1
        print(f"game {i + 1}: us={r0:.0f} opp={r1:.0f} "
              f"{'WIN' if r0 > r1 else ('LOSS' if r0 < r1 else 'DRAW')} ({dt:.1f}s)")

    n = max(1, args.games)
    print("-" * 50)
    print(f"vs {args.opponent}: {wins}W {draws}D {losses}L | "
          f"avg coins {total / n:.0f}")


if __name__ == "__main__":
    main()
