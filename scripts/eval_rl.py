# -*- coding: utf-8 -*-
"""Evaluate a trained PPO checkpoint against the heuristic baseline.

Usage:
    python scripts/eval_rl.py --ckpt rl/checkpoints/cur720.zip --games 5
    python scripts/eval_rl.py --policy heuristic          # baseline only
"""

import argparse
import contextlib
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rl.env_wrapper import KaggricultureGym  # noqa: E402
from rl.heuristic_policy import heuristic_action  # noqa: E402


def policy_action(model, obs):
    """Greedy macro action from the trained policy."""
    action, _ = model.predict(obs, deterministic=True)
    return np.asarray(action)


def run_game(policy, episode_steps, opponent, seed):
    """Run one game; return (my_coins, opp_coins).

    policy(feat, raw) receives both the 68-d feature vector (for learned
    policies) and the raw obs dict (for the heuristic).
    """
    env = KaggricultureGym(episode_steps=episode_steps, opponent=opponent)
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action = policy(obs, env.last_raw_obs)
        obs, _r, done, _t, info = env.step(action)
    return info["coins"], info["opp_coins"]


def make_policy(name, ckpt):
    if name == "heuristic":
        return lambda feat, raw: heuristic_action(raw)
    if name == "random":
        nvec = KaggricultureGym().action_space.nvec

        def _rand(feat, raw):
            return np.array([np.random.randint(n) for n in nvec])
        return _rand
    if name == "ppo":
        if not ckpt:
            raise SystemExit("--ckpt is required for --policy ppo")
        model = PPO.load(ckpt)

        def _ppo(feat, raw):
            return policy_action(model, feat)
        return _ppo
    raise SystemExit(f"unknown policy: {name}")


def evaluate(name, policy, args):
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        results = [run_game(policy, args.steps, args.opponent,
                            args.seed + i) for i in range(args.games)]
    mine = np.array([r[0] for r in results], dtype=float)
    opp = np.array([r[1] for r in results], dtype=float)
    wins = int((mine > opp).sum())
    print(f"{name:10s} coins mean={mine.mean():8.1f} median={np.median(mine):8.1f} "
          f"min={mine.min():7.1f} max={mine.max():7.1f} "
          f"wins={wins}/{args.games} opp_mean={opp.mean():.1f}", flush=True)
    return mine.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="ppo",
                    choices=["ppo", "heuristic", "random"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--opponent", default="random")
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-baseline", action="store_true",
                    help="also evaluate the heuristic on the same seeds")
    args = ap.parse_args()

    score = evaluate(args.policy, make_policy(args.policy, args.ckpt), args)
    if args.with_baseline:
        base = evaluate("heuristic", make_policy("heuristic", None), args)
        print(f"delta vs heuristic: {score - base:+.1f}", flush=True)


if __name__ == "__main__":
    main()
