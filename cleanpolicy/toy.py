"""Toy task with a known optimal action sequence (gate G3a: implementation-correctness test).

The agent must press actions 3 -> 1 -> 4 in order (13 actions, some masked each step).
Reward +1 for the correct next action, 0 and episode end otherwise. Optimal return = 3.
If DQN / Q-learning recover this, the learning code (replay, target net, masked Bellman target)
is working; it says nothing yet about the real cleaning environment.
"""
from __future__ import annotations

import numpy as np

OPTIMAL = [3, 1, 4]


class ToyEnv:
    n_actions = 13
    obs_dim = 19

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def _obs(self):
        o = np.zeros(self.obs_dim)
        o[self.t] = 1.0
        o[14] = (len(OPTIMAL) - self.t) / len(OPTIMAL)
        return o

    def _mask(self):
        m = self.rng.random(self.n_actions) < 0.6
        if self.t < len(OPTIMAL):
            m[OPTIMAL[self.t]] = True
        m[12] = True
        return m

    def reset(self):
        self.t = 0
        self.mask = self._mask()
        return self._obs(), {"mask": self.mask}

    def step(self, a):
        if self.t < len(OPTIMAL) and a == OPTIMAL[self.t]:
            self.t += 1
            done = self.t == len(OPTIMAL)
            self.mask = self._mask()
            return self._obs(), 1.0, done, False, {"mask": self.mask}
        return self._obs(), 0.0, True, False, {"mask": self.mask}


def train_toy(agent, episodes: int = 400):
    env = ToyEnv(0)
    returns = []
    for _ in range(episodes):
        s, info = env.reset()
        m, done, ret = info["mask"], False, 0.0
        while not done:
            a = agent.act(s, m)
            s2, r, done, _, info = env.step(a)
            agent.observe(s, a, r, s2, done, info["mask"])
            s, m, ret = s2, info["mask"], ret + r
        returns.append(ret)
    # greedy evaluation
    evals = []
    for _ in range(50):
        s, info = env.reset()
        m, done, ret = info["mask"], False, 0.0
        while not done:
            a = agent.act(s, m, greedy=True)
            s, r, done, _, info = env.step(a)
            m, ret = info["mask"], ret + r
        evals.append(ret)
    return returns, float(np.mean(evals))
