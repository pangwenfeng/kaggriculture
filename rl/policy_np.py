# -*- coding: utf-8 -*-
"""Pure-numpy policy inference for the Kaggle submission.

Loads weights exported by rl/export.py (a JSON file with the shared trunk
and one head per action dimension) and runs a deterministic forward pass
without torch, so the submission package stays small and fast to import.
"""

import json

import numpy as np

_ACTIVATIONS = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
}


class NumpyPolicy:
    """Deterministic MLP policy: trunk -> argmax per action head."""

    def __init__(self, weights_path):
        with open(weights_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self._init_from_data(data)

    @classmethod
    def from_json_text(cls, text):
        """Build from an inlined JSON string (used by the packaged main.py)."""
        policy = cls.__new__(cls)
        policy._init_from_data(json.loads(text))
        return policy

    def _init_from_data(self, data):
        self.n_feat = int(data["n_feat"])
        self.nvec = list(data["nvec"])
        self.act_fn = _ACTIVATIONS[data.get("activation", "tanh")]
        self.trunk = [(np.asarray(w, dtype=np.float32),
                       np.asarray(b, dtype=np.float32))
                      for w, b in data["trunk"]]
        self.heads = [(np.asarray(w, dtype=np.float32),
                       np.asarray(b, dtype=np.float32))
                      for w, b in data["heads"]]
        if len(self.heads) != len(self.nvec):
            raise ValueError("head count does not match action space")

    def act(self, obs_feat):
        """obs_feat: float vector of width n_feat -> list of ints."""
        x = np.asarray(obs_feat, dtype=np.float32)
        for w, b in self.trunk:
            x = self.act_fn(x @ w.T + b)
        action = []
        for (w, b), n in zip(self.heads, self.nvec):
            logits = x @ w.T + b
            action.append(int(np.argmax(logits[:n])))
        return np.asarray(action, dtype=np.int64)
