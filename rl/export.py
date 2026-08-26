# -*- coding: utf-8 -*-
"""Export a trained SB3 PPO checkpoint to pure-numpy JSON weights.

Usage:
    python rl/export.py --ckpt rl/models/cur240.zip --out rl/rl_weights.json

Checkpoints referenced for submission live in rl/models/ (tracked in git);
training intermediates/backups stay in rl/checkpoints/ (gitignored).

The JSON layout matches rl/policy_np.py: shared trunk layers (weight + bias
pairs, tanh activated) plus one linear head per action dimension.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch.nn as nn  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rl.action_space import NVEC  # noqa: E402
from rl.features import N_FEAT  # noqa: E402


def _linear_params(module):
    w = module.weight.detach().cpu().numpy().astype(np.float32)
    b = module.bias.detach().cpu().numpy().astype(np.float32)
    return [w.tolist(), b.tolist()]


def _activation_name(net_modules):
    """Detect activation from the non-Linear modules of the trunk."""
    for m in net_modules:
        if isinstance(m, nn.Linear):
            continue
        for name, cls in (("tanh", nn.Tanh), ("relu", nn.ReLU)):
            if isinstance(m, cls):
                return name
        raise SystemExit(f"unsupported activation module: {m}")
    raise SystemExit("no activation module found in trunk")


def export(ckpt_path, out_path):
    model = PPO.load(ckpt_path)
    policy = model.policy

    trunk_modules = list(policy.mlp_extractor.policy_net)
    trunk = [_linear_params(m) for m in trunk_modules if isinstance(m, nn.Linear)]
    if not trunk:
        raise SystemExit("no trunk layers found; unexpected policy layout")

    action_net = policy.action_net
    if not isinstance(action_net, nn.Linear):
        raise SystemExit(f"unexpected action_net type: {type(action_net)}")
    w = action_net.weight.detach().cpu().numpy().astype(np.float32)
    b = action_net.bias.detach().cpu().numpy().astype(np.float32)
    if w.shape[0] != sum(NVEC):
        raise SystemExit(f"action_net output {w.shape[0]} != sum(nvec)={sum(NVEC)}")
    # SB3 emits one flattened Linear for MultiDiscrete; split rows per head.
    heads, row = [], 0
    for n in NVEC:
        heads.append([w[row:row + n].tolist(), b[row:row + n].tolist()])
        row += n

    data = {
        "n_feat": N_FEAT,
        "nvec": NVEC,
        "activation": _activation_name(trunk_modules),
        "trunk": trunk,
        "heads": heads,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"exported {ckpt_path} -> {out_path} ({size_kb:.0f} KiB, "
          f"trunk={len(trunk)} layers, heads={len(heads)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "rl", "rl_weights.json"))
    args = ap.parse_args()
    export(args.ckpt, args.out)


if __name__ == "__main__":
    main()
