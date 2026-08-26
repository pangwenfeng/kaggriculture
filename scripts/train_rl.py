# -*- coding: utf-8 -*-
"""PPO training for the Kaggriculture macro-action policy.

Usage:
    # single stage
    python scripts/train_rl.py --steps 96 --timesteps 200000 --out rl/checkpoints/stage1

    # full curriculum (96 -> 240 -> 720 steps), resuming between stages
    python scripts/train_rl.py --curriculum --timesteps 200000

Checkpoints land in rl/checkpoints/; tensorboard logs in rl/logs/.
After evaluation, copy the chosen delivery checkpoint to rl/models/ (the only
checkpoint folder referenced for submission; tracked in git), e.g.:
    Copy-Item rl/checkpoints/cur240.zip rl/models/cur240.zip
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import (  # noqa: E402
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from rl.action_space import NVEC  # noqa: E402
from rl.env_wrapper import KaggricultureGym, make_env  # noqa: E402
from rl.heuristic_policy import heuristic_action  # noqa: E402

CKPT_DIR = os.path.join(ROOT, "rl", "checkpoints")
LOG_DIR = os.path.join(ROOT, "rl", "logs")


class CoinsCallback(BaseCallback):
    """Log per-episode final coins (the metric that actually matters)."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.coins = []
        self.last_print = 0

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if info.get("coins") is not None:
                self.coins.append(info["coins"])
        if self.num_timesteps - self.last_print >= 20000 and self.coins:
            recent = self.coins[-20:]
            print(f"[t={self.num_timesteps}] episodes={len(self.coins)} "
                  f"recent avg coins={np.mean(recent):.0f} "
                  f"best={max(self.coins):.0f}", flush=True)
            self.last_print = self.num_timesteps
        return True


def build_vec_env(episode_steps, opponent, n_envs, seed):
    env_fns = [make_env(episode_steps=episode_steps, opponent=opponent,
                        seed=seed + i) for i in range(n_envs)]
    return SubprocVecEnv(env_fns, start_method="spawn")


def collect_bc_data(episode_steps, opponent, n_games, seed):
    """(features, macro actions) pairs from heuristic rollouts."""
    feats, acts = [], []
    for g in range(n_games):
        env = KaggricultureGym(episode_steps=episode_steps, opponent=opponent)
        obs, _ = env.reset(seed=seed + 1000 + g)
        done = False
        while not done:
            macro = heuristic_action(env.last_raw_obs)
            feats.append(obs.copy())
            acts.append(macro.copy())
            obs, _r, done, _t, _i = env.step(macro)
        print(f"[bc] rollout {g + 1}/{n_games} coins={_i.get('coins', 0):.0f}",
              flush=True)
    return np.array(feats, dtype=np.float32), np.array(acts, dtype=np.int64)


def bc_pretrain(model, feats, acts, epochs=30, batch_size=512, lr=1e-3):
    """Supervised warm-start: match the heuristic's macro choices per head."""
    policy = model.policy
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    obs_t = torch.as_tensor(feats)
    act_t = torch.as_tensor(acts)
    n = len(feats)
    rng = np.random.default_rng(0)
    for epoch in range(epochs):
        total = 0.0
        for idx in np.array_split(rng.permutation(n),
                                  max(1, n // batch_size)):
            latent_pi, _ = policy.mlp_extractor(obs_t[idx])
            logits = policy.action_net(latent_pi)
            loss = torch.tensor(0.0)
            col = 0
            for d, k in enumerate(NVEC):
                loss = loss + F.cross_entropy(logits[:, col:col + k],
                                              act_t[idx, d])
                col += k
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if (epoch + 1) % 10 == 0:
            print(f"[bc] epoch {epoch + 1}/{epochs} loss={total / n:.4f}",
                  flush=True)


def train_stage(args, episode_steps, out_name, resume_path=None):
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"=== stage {out_name}: {episode_steps} steps vs '{args.opponent}' "
          f"resume={resume_path} ===", flush=True)

    vec_env = build_vec_env(episode_steps, args.opponent, args.n_envs, args.seed)
    n_steps = min(1024, max(256, (episode_steps // args.n_envs + 1) * args.n_envs))
    ppo_kwargs = dict(
        learning_rate=args.lr,
        n_steps=n_steps,
        batch_size=args.batch_size,
        n_epochs=6,
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        verbose=1,
        seed=args.seed,
    )
    if resume_path:
        model = PPO.load(resume_path, env=vec_env, **{
            k: v for k, v in ppo_kwargs.items() if k != "policy_kwargs"})
    else:
        model = PPO("MlpPolicy", vec_env, tensorboard_log=LOG_DIR, **ppo_kwargs)
        if args.bc:
            print(f"[bc] collecting {args.bc} heuristic rollouts "
                  f"({episode_steps} steps)...", flush=True)
            feats, acts = collect_bc_data(episode_steps, args.opponent,
                                          args.bc, args.seed)
            bc_pretrain(model, feats, acts)

    ckpt_path = os.path.join(CKPT_DIR, out_name)
    callbacks = CallbackList([
        CoinsCallback(),
        CheckpointCallback(save_freq=max(1, args.timesteps // 5),
                           save_path=CKPT_DIR, name_prefix=out_name),
    ])
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks,
                progress_bar=False)
    model.save(ckpt_path)
    vec_env.close()
    print(f"=== stage {out_name} done in {time.time() - t0:.0f}s -> "
          f"{ckpt_path}.zip ===", flush=True)
    return ckpt_path + ".zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--opponent", default="random")
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--bc", type=int, default=0,
                    help="warm-start with N heuristic rollouts (stage 1 only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out", default="ppo")
    ap.add_argument("--curriculum", action="store_true",
                    help="run 96 -> 240 -> 720 stages, resuming each")
    args = ap.parse_args()

    if args.curriculum:
        path = args.resume
        for stage_steps, name in ((96, "cur96"), (240, "cur240"),
                                  (720, "cur720")):
            path = train_stage(args, stage_steps, name, resume_path=path)
    else:
        train_stage(args, args.steps, args.out, resume_path=args.resume)


if __name__ == "__main__":
    main()
