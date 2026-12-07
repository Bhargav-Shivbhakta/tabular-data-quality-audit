"""DQN, Double DQN and Dueling DQN in pure NumPy (no deep-learning framework needed).

Network: obs(19) -> 128 -> 128 -> Q(13), ReLU, Huber loss, Adam.
Dueling : obs -> 128 -> 128 -> [V(1), A(13)];  Q = V + A - mean(A)
Replay buffer 50k, batch 64, epsilon-greedy with action masking, gamma = 0.99. The target network is
synced every `target_sync` updates: 500 by default, 200 in all reported runs (set in
experiments._make_agent and stored in every saved model).

Masking rule (frozen contract): invalid actions get Q = -inf when acting AND inside the Bellman
target, so the target is  r + gamma * max_{a' valid in s'} Q_target(s', a').
Double DQN: a* = argmax_{valid a'} Q_online(s', a');  target uses Q_target(s', a*).
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

NEG = -1e9


@dataclass
class DQNConfig:
    hidden: int = 128
    lr: float = 1e-3
    gamma: float = 0.99
    buffer: int = 50_000
    batch: int = 64
    target_sync: int = 500
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 3000
    warmup: int = 200
    train_every: int = 1
    huber_delta: float = 1.0
    double: bool = False
    dueling: bool = False
    seed: int = 0


class MLP:
    """Small fully-connected network with manual forward/backward and Adam."""

    def __init__(self, sizes: List[int], rng: np.random.Generator, dueling: bool = False):
        self.dueling = dueling
        self.params: Dict[str, np.ndarray] = {}
        body = sizes[:-1]
        for i in range(len(body) - 1):
            self.params[f"W{i}"] = rng.normal(0, np.sqrt(2 / body[i]), (body[i], body[i + 1]))
            self.params[f"b{i}"] = np.zeros(body[i + 1])
        self.nb = len(body) - 1
        h, out = body[-1], sizes[-1]
        if dueling:
            self.params["Wv"] = rng.normal(0, np.sqrt(1 / h), (h, 1))
            self.params["bv"] = np.zeros(1)
            self.params["Wa"] = rng.normal(0, np.sqrt(1 / h), (h, out))
            self.params["ba"] = np.zeros(out)
        else:
            self.params["Wo"] = rng.normal(0, np.sqrt(1 / h), (h, out))
            self.params["bo"] = np.zeros(out)
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x: np.ndarray, cache: bool = False):
        acts = [x]
        h = x
        for i in range(self.nb):
            h = np.maximum(0, h @ self.params[f"W{i}"] + self.params[f"b{i}"])
            acts.append(h)
        if self.dueling:
            V = h @ self.params["Wv"] + self.params["bv"]
            Adv = h @ self.params["Wa"] + self.params["ba"]
            q = V + Adv - Adv.mean(axis=1, keepdims=True)
        else:
            q = h @ self.params["Wo"] + self.params["bo"]
        if cache:
            self._acts = acts
        return q

    def backward(self, dq: np.ndarray) -> Dict[str, np.ndarray]:
        acts = self._acts
        h = acts[-1]
        g: Dict[str, np.ndarray] = {}
        if self.dueling:
            n_out = dq.shape[1]
            dV = dq.sum(axis=1, keepdims=True)
            dA = dq - dq.sum(axis=1, keepdims=True) / n_out
            g["Wv"], g["bv"] = h.T @ dV, dV.sum(0)
            g["Wa"], g["ba"] = h.T @ dA, dA.sum(0)
            dh = dV @ self.params["Wv"].T + dA @ self.params["Wa"].T
        else:
            g["Wo"], g["bo"] = h.T @ dq, dq.sum(0)
            dh = dq @ self.params["Wo"].T
        for i in reversed(range(self.nb)):
            dh = dh * (acts[i + 1] > 0)
            g[f"W{i}"] = acts[i].T @ dh
            g[f"b{i}"] = dh.sum(0)
            if i > 0:
                dh = dh @ self.params[f"W{i}"].T
        return g

    def adam(self, g: Dict[str, np.ndarray], lr: float, b1=0.9, b2=0.999, eps=1e-8, clip=10.0):
        self.t += 1
        norm = np.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
        scale = min(1.0, clip / (norm + 1e-12))
        for k in self.params:
            gk = g[k] * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= lr * mh / (np.sqrt(vh) + eps)

    def copy_from(self, other: "MLP"):
        for k in self.params:
            self.params[k] = other.params[k].copy()


class Replay:
    def __init__(self, cap: int, obs_dim: int, n_actions: int):
        self.cap, self.i, self.full = cap, 0, False
        self.s = np.zeros((cap, obs_dim))
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap)
        self.s2 = np.zeros((cap, obs_dim))
        self.d = np.zeros(cap)
        self.m2 = np.zeros((cap, n_actions), dtype=bool)

    def add(self, s, a, r, s2, done, mask2):
        j = self.i
        self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j], self.m2[j] = s, a, r, s2, float(done), mask2
        self.i = (self.i + 1) % self.cap
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, n, rng):
        idx = rng.integers(0, len(self), size=n)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx], self.m2[idx]


def masked_max_target(q_next_target: np.ndarray, mask_next: np.ndarray,
                      q_next_online: Optional[np.ndarray] = None) -> np.ndarray:
    """max over VALID next actions (Double DQN: argmax by online net, value by target net)."""
    if q_next_online is None:
        return np.where(mask_next, q_next_target, NEG).max(axis=1)
    a_star = np.where(mask_next, q_next_online, NEG).argmax(axis=1)
    return q_next_target[np.arange(len(a_star)), a_star]


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig = DQNConfig()):
        self.cfg, self.n_actions, self.obs_dim = cfg, n_actions, obs_dim
        self.rng = np.random.default_rng(cfg.seed)
        sizes = [obs_dim, cfg.hidden, cfg.hidden, n_actions]
        self.q = MLP(sizes, self.rng, cfg.dueling)
        self.qt = MLP(sizes, self.rng, cfg.dueling)
        self.qt.copy_from(self.q)
        self.buf = Replay(cfg.buffer, obs_dim, n_actions)
        self.steps = 0
        self.updates = 0
        self.log: Dict[str, list] = {"td_loss": [], "q_mean": [], "q_max": []}

    @property
    def name(self) -> str:
        c = self.cfg
        return "dueling_dqn" if c.dueling else ("double_dqn" if c.double else "dqn")

    def epsilon(self) -> float:
        c = self.cfg
        f = min(1.0, self.steps / max(c.eps_decay_steps, 1))
        return c.eps_start + f * (c.eps_end - c.eps_start)

    def act(self, obs: np.ndarray, mask: np.ndarray, greedy: bool = False) -> int:
        valid = np.flatnonzero(mask)
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.choice(valid))
        q = self.q.forward(obs[None])[0]
        return int(np.where(mask, q, NEG).argmax())

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.q.forward(obs[None])[0]

    def observe(self, s, a, r, s2, done, mask2):
        self.buf.add(s, a, r, s2, done, mask2)
        self.steps += 1
        if len(self.buf) >= max(self.cfg.warmup, self.cfg.batch) and self.steps % self.cfg.train_every == 0:
            self.update()

    def update(self):
        c = self.cfg
        s, a, r, s2, d, m2 = self.buf.sample(c.batch, self.rng)
        q_next_t = self.qt.forward(s2)
        q_next_o = self.q.forward(s2) if c.double else None
        nxt = masked_max_target(q_next_t, m2, q_next_o)
        nxt = np.where(m2.any(axis=1), nxt, 0.0)
        y = r + c.gamma * (1 - d) * nxt
        q = self.q.forward(s, cache=True)
        qa = q[np.arange(len(a)), a]
        err = qa - y
        dl = np.where(np.abs(err) <= c.huber_delta, err, c.huber_delta * np.sign(err)) / len(a)
        dq = np.zeros_like(q)
        dq[np.arange(len(a)), a] = dl
        g = self.q.backward(dq)
        self.q.adam(g, c.lr)
        self.updates += 1
        if self.updates % c.target_sync == 0:
            self.qt.copy_from(self.q)
        loss = np.where(np.abs(err) <= c.huber_delta, 0.5 * err ** 2,
                        c.huber_delta * (np.abs(err) - 0.5 * c.huber_delta)).mean()
        if self.updates % 10 == 0:
            self.log["td_loss"].append(float(loss))
            self.log["q_mean"].append(float(qa.mean()))
            self.log["q_max"].append(float(q.max()))

    # ------------------------------------------------------------------ persistence
    def save(self, path: str):
        arrays = {f"q_{k}": v for k, v in self.q.params.items()}
        arrays.update({f"t_{k}": v for k, v in self.qt.params.items()})
        np.savez_compressed(path, cfg=np.array([str(asdict(self.cfg))]), obs_dim=self.obs_dim,
                            n_actions=self.n_actions, **arrays)

    @classmethod
    def load(cls, path: str) -> "DQNAgent":
        z = np.load(path, allow_pickle=False)
        cfg = DQNConfig(**ast.literal_eval(str(z["cfg"][0])))
        agent = cls(int(z["obs_dim"]), int(z["n_actions"]), cfg)
        for k in agent.q.params:
            agent.q.params[k] = z[f"q_{k}"]
            agent.qt.params[k] = z[f"t_{k}"]
        return agent
