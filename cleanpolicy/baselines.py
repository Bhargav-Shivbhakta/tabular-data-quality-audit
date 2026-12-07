"""Baseline policies and the shared episode runner.

All policies act through the same CleaningEnv (same actions, masks, horizon H = 6):
  no_clean, random, fixed_pipeline, rule_based, greedy (one-step lookahead on the main reward),
  best_fixed_truth  (strongest non-RL: best global sequence chosen on validation with truth),
  best_fixed_proxy  (best global sequence chosen on validation with the observable main reward),
  condition_specific (best sequence per condition type, chosen on validation -- headroom, E15),
  oracle (best sequence per TEST instance using truth -- upper bound only, never a competitor).
"""
from __future__ import annotations

import itertools
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import actions as A
from .corruption import CorruptedInstance
from .env import CleaningEnv
from .evaluator import evaluate

FIXED_PIPELINE = [9, 7, 8, 4, 0, 2]  # dedup, typos, linked rule, clip(3*IQR), median, mode


def run_episode(env: CleaningEnv, inst: CorruptedInstance, policy: Callable, learn=None):
    """Play one episode. `policy(obs, mask, env) -> action`. Returns final table, trace, return."""
    t0 = time.time()
    obs, info = env.reset(inst)
    mask = info["mask"]
    ret, trace = 0.0, []
    done = False
    while not done:
        a = policy(obs, mask, env)
        obs2, r, done, _, info = env.step(a)
        if learn is not None and not info.get("invalid"):
            learn(obs, a, r, obs2, done, info["mask"])
        trace.append(a)
        ret += r
        obs, mask = obs2, info["mask"]
        if info.get("invalid"):
            break
    return env.df, trace, ret, time.time() - t0


# ------------------------------------------------------------------ simple policies
def no_clean(obs, mask, env):
    return A.STOP


def make_random(seed=0, p_stop=1 / 6):
    rng = np.random.default_rng(seed)

    def pol(obs, mask, env):
        valid = np.flatnonzero(mask[:A.STOP])
        if len(valid) == 0 or rng.random() < p_stop:
            return A.STOP
        return int(rng.choice(valid))
    return pol


def make_sequence(seq: Sequence[int]):
    """Run a fixed sequence, skipping actions that are masked at that point, then STOP."""
    state = {"pos": 0}

    def pol(obs, mask, env):
        if env.t == 0:
            state["pos"] = 0
        for i in range(state["pos"], len(seq)):
            if mask[seq[i]]:
                state["pos"] = i + 1
                return seq[i]
        state["pos"] = len(seq)
        return A.STOP
    pol.seq = tuple(seq)
    return pol


def rule_based(obs, mask, env):
    """Hand-written rules on the observation: duplicates -> typos -> linked -> outliers -> impute."""
    order = []
    if obs[7] > 0:
        order.append(9)
    if obs[8] > 0:
        order.append(10)
    if obs[3] > 0:
        order.append(7)
    if obs[4] > 0:
        order.append(8)
    if obs[5] > 0.02:
        order.append(4)
    if obs[0] > 0:
        order.append(1 if obs[18] > 0.5 else 0)
    if obs[1] > 0:
        order.append(2)
    for a in order:
        if mask[a] and env.uses[a] == 0:
            return a
    return A.STOP


def greedy(obs, mask, env):
    """Try every valid action from the current state, keep the best immediate main reward."""
    best_a, best_r = A.STOP, 0.0
    snap = env.snapshot()
    for a in np.flatnonzero(mask[:A.STOP]):
        _, r, _, _, _ = env.step(int(a))
        env.restore(snap)
        env.t = snap[1]
        if r > best_r:
            best_a, best_r = int(a), r
    return best_a


# ------------------------------------------------------------------ sequence search
def enumerate_sequences(env: CleaningEnv, inst: CorruptedInstance, score: Callable, max_len: int = 3,
                        beam: int = 20, horizon: int = 6) -> Dict[tuple, float]:
    """Score sequences on one instance: exhaustive DFS to `max_len`, then beam search to `horizon`.
    `score(env) -> float` is evaluated on the table after the sequence (and STOP)."""
    env.reset(inst)
    scores: Dict[tuple, float] = {(): score(env)}
    frontier = [((), env.snapshot())]
    for depth in range(1, horizon + 1):
        nxt = []
        for seq, snap in frontier:
            env.restore(snap)
            for a in np.flatnonzero(snap[-1][:A.STOP]):
                env.restore(snap)
                env.step(int(a))
                s = seq + (int(a),)
                scores[s] = score(env)
                nxt.append((s, env.snapshot()))
        if not nxt:
            break
        if depth >= max_len:
            nxt.sort(key=lambda x: scores[x[0]], reverse=True)
            nxt = nxt[:beam]
        frontier = nxt
    return scores


def truth_score(sd):
    return lambda env: evaluate(env.df, env.inst, env.schema, sd)["J"]


def proxy_score(env):
    # cumulative observable improvement: same terms as the main reward, evaluated end-to-end
    q_gain = (env.Q - env.Q0) / max(1 - env.Q0, 0.01)
    u_gain = np.clip((env.U - env.U0) / 0.05, -1, 1)
    loss = env.cells_changed / env.n_cells0 / max(1 - env.Q0, 0.01)
    return 2.0 * q_gain + 1.5 * u_gain - 2.0 * min(2.0, loss) - 0.1 * len(env.history)


def select_best_sequence(env: CleaningEnv, instances: List[CorruptedInstance], score_fn,
                         max_len=3, beam=20, top_k=10, horizon=6) -> tuple:
    """Best single global sequence: candidates = top-k sequences of each instance's search; each
    candidate is then replayed on ALL instances (skip-if-masked semantics) and the best mean wins."""
    cands = set()
    for inst in instances:
        sc = enumerate_sequences(env, inst, score_fn, max_len, beam, horizon)
        cands.update(s for s, _ in sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:top_k])
    best, best_v = (), -np.inf
    for seq in cands:
        vals = []
        for inst in instances:
            run_episode(env, inst, make_sequence(seq))
            vals.append(score_fn(env))
        v = float(np.mean(vals))
        if v > best_v:
            best, best_v = seq, v
    return best


def oracle_best(env: CleaningEnv, inst: CorruptedInstance, sd, max_len=3, beam=20, horizon=6):
    prev, env.use_utility = env.use_utility, False
    scores = enumerate_sequences(env, inst, truth_score(sd), max_len, beam, horizon)
    env.use_utility = prev
    return max(scores.items(), key=lambda kv: kv[1])[0]
