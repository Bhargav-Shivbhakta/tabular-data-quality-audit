"""Tabular Q-learning on a discretized state (core diagnostic, E9).

State key = 3-bin discretization of observation features 0-5 and 9
(missing_num, missing_cat, range_viol, domain_viol, cross_viol, anomaly_rate, rows_kept)
plus the step count. Different datasets that share a key are aliased -- this shows why function
approximation (DQN) is needed for the continuous observation.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

KEY_FEATURES = [0, 1, 2, 3, 4, 5, 9]
BINS = np.array([0.02, 0.25])  # on the amplified [0,1] scale: none / some / many


class TabularQAgent:
    name = "tabular_q"

    def __init__(self, n_actions: int, alpha: float = 0.2, gamma: float = 0.99, eps_start: float = 1.0,
                 eps_end: float = 0.05, eps_decay_steps: int = 3000, seed: int = 0):
        self.n_actions, self.alpha, self.gamma = n_actions, alpha, gamma
        self.eps_start, self.eps_end, self.eps_decay_steps = eps_start, eps_end, eps_decay_steps
        self.Q = defaultdict(lambda: np.zeros(n_actions))
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.log = {"td_loss": [], "q_mean": [], "q_max": []}

    def key(self, obs: np.ndarray) -> tuple:
        b = tuple(int(np.digitize(obs[i], BINS)) for i in KEY_FEATURES)
        return b + (int(round((1 - obs[14]) * 6)),)

    def epsilon(self) -> float:
        f = min(1.0, self.steps / max(self.eps_decay_steps, 1))
        return self.eps_start + f * (self.eps_end - self.eps_start)

    def act(self, obs, mask, greedy=False):
        valid = np.flatnonzero(mask)
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.choice(valid))
        q = self.Q[self.key(obs)]
        return int(np.where(mask, q, -1e9).argmax())

    def observe(self, s, a, r, s2, done, mask2):
        k, k2 = self.key(s), self.key(s2)
        nxt = 0.0 if done or not mask2.any() else np.where(mask2, self.Q[k2], -1e9).max()
        td = r + self.gamma * nxt - self.Q[k][a]
        self.Q[k][a] += self.alpha * td
        self.steps += 1
        if self.steps % 10 == 0:
            self.log["td_loss"].append(float(0.5 * td * td))
            self.log["q_mean"].append(float(self.Q[k][a]))
            self.log["q_max"].append(float(self.Q[k].max()))

    @property
    def n_states(self) -> int:
        return len(self.Q)
