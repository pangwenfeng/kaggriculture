"""Parity check: SB3 checkpoint vs exported numpy weights (full 720-step game)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import PPO

from rl.env_wrapper import KaggricultureGym
from rl.policy_np import NumpyPolicy

CKPT = sys.argv[1] if len(sys.argv) > 1 else "rl/checkpoints/cur240.zip"
WEIGHTS = sys.argv[2] if len(sys.argv) > 2 else "rl/rl_weights.json"

model = PPO.load(CKPT)
np_policy = NumpyPolicy(WEIGHTS)

mismatch = 0
total = 0
env = KaggricultureGym(episode_steps=720)
feat, _ = env.reset(seed=42)
done = False
while not done:
    feat = np.asarray(feat, dtype=np.float32)
    sb3_act, _ = model.predict(feat, deterministic=True)
    np_act = np_policy.act(feat)
    total += 1
    if not np.array_equal(np.asarray(sb3_act), np.asarray(np_act)):
        mismatch += 1
    feat, _rew, done, _trunc, info = env.step(np_act)
print(f"parity: {total - mismatch}/{total} matching, coins={info.get('coins')}")
