# -*- coding: utf-8 -*-
"""Gymnasium wrapper around kaggle-environments' kaggriculture.

Drives the game through the built-in env.train() interface:
step() returns (obs, money_diff, done, info). Reward = money diff (dense)
+ terminal log-margin vs the opponent + small penalty for wasted turns.
"""

import contextlib
import io
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agent.state import parse
from rl.action_space import NVEC
from rl.executor import execute
from rl.features import N_FEAT, build_features


def _quiet():
    """Suppress OpenSpiel import/init noise from kaggle_environments."""
    return contextlib.redirect_stdout(io.StringIO()), \
        contextlib.redirect_stderr(io.StringIO())


class KaggricultureGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, episode_steps=720, opponent="random",
                 dense_scale=0.005, terminal_scale=1.0, wasted_penalty=0.01):
        super().__init__()
        self.episode_steps = int(episode_steps)
        self.opponent = opponent
        self.dense_scale = float(dense_scale)
        self.terminal_scale = float(terminal_scale)
        self.wasted_penalty = float(wasted_penalty)

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(N_FEAT,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(np.array(NVEC, dtype=np.int64))

        self._env = None
        self._trainer = None
        self._last_feat = np.zeros(N_FEAT, dtype=np.float32)
        self.last_raw_obs = None  # raw obs dict, exposed for heuristic policies

    # -- lifecycle ---------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        from kaggle_environments import make  # deferred: import is noisy
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self._env = make(
                "kaggriculture",
                configuration={"episodeSteps": self.episode_steps},
                debug=False)
            self._trainer = self._env.train([None, self.opponent])
            obs = self._trainer.reset()
        self.last_raw_obs = obs
        self._last_feat = build_features(obs)
        return self._last_feat, {}

    def step(self, action):
        gs = parse(self._last_obs_dict())
        full_action, meta = execute(gs, action)
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            obs, money_diff, done, _info = self._trainer.step(full_action)

        reward = self.dense_scale * float(money_diff or 0.0)
        if meta.get("wasted"):
            reward -= self.wasted_penalty

        terminated = bool(done)
        info = {"wasted": meta.get("wasted", False)}
        if terminated:
            mine = float(self._env.steps[-1][0].reward or 0.0)
            opp = float(self._env.steps[-1][1].reward or 0.0)
            info["coins"], info["opp_coins"] = mine, opp
            reward += self.terminal_scale * (math.log1p(max(mine, 0.0))
                                             - math.log1p(max(opp, 0.0)))
        elif obs is not None:
            self.last_raw_obs = obs
            self._last_feat = build_features(obs)

        return self._last_feat, float(reward), terminated, False, info

    # -- internals -----------------------------------------------------------
    def _last_obs_dict(self):
        """Raw obs dict of our player at the current (pre-action) step."""
        step_entry = self._env.steps[-1]
        obs = step_entry[0].observation
        return obs if isinstance(obs, dict) else dict(obs)


def make_env(episode_steps=720, opponent="random", seed=0, dense_scale=0.005):
    """Factory for SubprocVecEnv (must stay picklable on Windows/spawn)."""
    def _init():
        env = KaggricultureGym(episode_steps=episode_steps, opponent=opponent,
                               dense_scale=dense_scale)
        env.reset(seed=seed)
        return env
    return _init
