"""Experiment stages E1-E15. Each stage writes CSV/JSON (and the plots stage writes PNG charts)
to results/<dataset>/. Every stage can be run on its own; `all` runs them in order.

  profile   E1  source profiling, DQ dimensions, rule catalog
  detect    E2  detector comparison (IQR, MAD, Isolation Forest, rules)
  order     E6  cleaning-order sensitivity
  search        select best fixed sequences (proxy / truth) and condition-specific sequences
  weights       choose the reward weights on validation data (short DQN run per candidate)
  train     E7, E8, E9  train RL agents (algorithms x reward variants x seeds)
  evaluate  E3, E4, E5, E10, E12, E13, E15  all policies on the held-out test pool
  plots         charts for poster and report
"""
from __future__ import annotations

import itertools
import json
import os
import time
import warnings
import zlib
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from . import actions as A
from .agents.dqn import DQNAgent, DQNConfig
from .agents.tabular import TabularQAgent
from .baselines import (FIXED_PIPELINE, greedy, make_random, make_sequence, no_clean, oracle_best,
                        proxy_score, rule_based, run_episode, select_best_sequence, truth_score)
from .config import RunConfig
from .corruption import (CONDITIONS, HELDOUT_CONDITIONS, HELDOUT_SEVERITY, TRAIN_CONDITIONS,
                         TRAIN_SEVERITIES, Corruptor, conditions_for, sample_rows)
from .datasets import Dataset, load_dataset
from .env import OBS_NAMES, CleaningEnv, UtilityProbe
from .evaluator import downstream, evaluate, evaluate_subgroups
from .quality.profile import dq_dimensions, profile
from .quality.rules import RuleRegistry

warnings.filterwarnings("ignore")


def _h(text: str) -> int:
    """Stable small hash (Python's hash() changes between runs)."""
    return zlib.crc32(text.encode()) % 997

ORDER_SETS = {  # actions whose permutations are compared in E6
    "mixed_spike_missing": [6, 4, 1, 0],
    "mixed_cat_missing": [7, 8, 2, 3],
    "mixed_dup_noise": [10, 4, 1, 0],
}


# ============================================================================ shared setup
@dataclass
class Setup:
    cfg: RunConfig
    ds: Dataset
    corruptor: Corruptor
    sd: Dict[str, float]
    utility: UtilityProbe
    out: str

    @property
    def schema(self):
        return self.ds.schema

    def reward_weights(self) -> Optional[dict]:
        p = os.path.join(self.out, "reward_weights.json")
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)["weights"]
        return None

    def env(self, reward="main", seed=0, weights: Optional[dict] = None) -> CleaningEnv:
        w = weights if weights is not None else self.reward_weights()
        return CleaningEnv(self.schema, self.utility, self.sd, reward=reward, seed=seed, weights=w)

    def instance(self, partition: str, condition: str, severity: float, seed: int):
        rng = np.random.default_rng(seed + 7919)
        rows = None if self.schema.name == "bc" else self.cfg.rows_per_instance
        base = sample_rows(self.ds.part(partition), rows, rng)
        return self.corruptor.corrupt(base, condition, severity, seed, partition)

    def train_pool(self, seed: int = 0):
        conds = conditions_for(self.schema, TRAIN_CONDITIONS)
        rng = np.random.default_rng(10_000 + seed)
        pool = []
        for i in range(self.cfg.train_pool):
            c = conds[i % len(conds)]
            sev = TRAIN_SEVERITIES[int(rng.integers(len(TRAIN_SEVERITIES)))]
            pool.append(self.instance("train", c, sev, 20_000 + 1000 * seed + i))
        return pool

    def val_pool(self):
        conds = conditions_for(self.schema, TRAIN_CONDITIONS)
        return [self.instance("val_tune", c, 0.10, 30_000 + i) for i, c in enumerate(conds)]

    def test_pool(self):
        """In-distribution conditions x severities, held-out severity, and unseen mixture."""
        conds = conditions_for(self.schema, TRAIN_CONDITIONS)
        pool = []
        for s in self.cfg.test_seeds:
            for c in conds:
                for sev in TRAIN_SEVERITIES:
                    pool.append(("in_distribution", self.instance("test", c, sev, 40_000 + s * 97 + _h(c) + int(sev * 100))))
                pool.append(("heldout_severity", self.instance("test", c, HELDOUT_SEVERITY, 50_000 + s * 97 + _h(c))))
            for c in conditions_for(self.schema, HELDOUT_CONDITIONS):
                pool.append(("heldout_mixture", self.instance("test", c, 0.10, 60_000 + s)))
        return pool


def setup(cfg: RunConfig, **load_kw) -> Setup:
    ds = load_dataset(cfg.dataset, cfg.data_dir, **load_kw)
    out = os.path.join(cfg.out_dir, cfg.dataset)
    os.makedirs(out, exist_ok=True)
    corr = Corruptor(ds.schema, ds.part("train"))
    util = UtilityProbe(ds.schema, ds.part("val_probe"))   # disjoint from the validation tuning tables
    with open(os.path.join(out, "manifest.json"), "w") as f:
        ds.manifest["validation_use"] = {
            "val_probe_rows": int(len(ds.part("val_probe"))), "val_tune_rows": int(len(ds.part("val_tune"))),
            "note": "val_probe: clean sample for the reward's validation utility; val_tune: tables for choosing "
                    "reward weights and fixed sequences; the two halves are disjoint; test rows are used only for final results"}
        json.dump({"dataset": ds.manifest, "schema": ds.schema.describe(), "config": cfg.to_dict()}, f, indent=2, default=str)
    return Setup(cfg, ds, corr, ds.train_sd(), util, out)


def _save(df: pd.DataFrame, S: Setup, name: str):
    p = os.path.join(S.out, name)
    df.to_csv(p, index=False)
    return p


# ============================================================================ E1 profiling
def stage_profile(S: Setup):
    s, rules = S.schema, RuleRegistry(S.schema)
    raw = S.ds.raw.copy()
    raw_feats = [c for c in s.features if c in raw.columns]
    _save(profile(raw, s), S, "E1_profile_raw.csv")
    cat = rules.catalog()
    viol = rules.violation_counts(raw)
    _save(cat.merge(viol, on=["rule_id", "kind"]), S, "E1_rule_catalog.csv")
    dims = []
    dims.append({"table": "raw (as published)", **dq_dimensions(raw, s, rules)})
    dims.append({"table": "clean reference", **dq_dimensions(S.ds.reference, s, rules)})
    for c in ["missing", "mixed_cat_missing", "mixed_dup_noise"]:
        if c in conditions_for(s, TRAIN_CONDITIONS):
            inst = S.instance("test", c, 0.10, 1)
            dims.append({"table": f"corrupted ({c}, 10%)", **dq_dimensions(inst.dirty, s, rules)})
    _save(pd.DataFrame(dims), S, "E1_dq_dimensions.csv")
    native = {"raw_rows": len(raw), "reference_rows": len(S.ds.reference),
              "raw_missing_cells": int(raw[raw_feats].isna().sum().sum()),
              "raw_exact_duplicate_rows": int(raw.duplicated().sum()),
              **{k: v for k, v in S.ds.manifest.items() if isinstance(v, (int, float, str))}}
    with open(os.path.join(S.out, "E1_native_defects.json"), "w") as f:
        json.dump(native, f, indent=2, default=str)
    print(f"[E1] profile written ({len(cat)} rules)")


# ============================================================================ E2 detection
def stage_detect(S: Setup):
    s = S.schema
    if not s.numeric:
        return
    rows = []
    for c in conditions_for(s, ["noise", "mixed_spike_missing", "mixed_dup_noise"]):
        for seed in S.cfg.test_seeds:
            inst = S.instance("test", c, 0.10, 70_000 + seed)
            d = inst.dirty.loc[inst._truth.clean.index]
            mask = inst._truth.mask[s.numeric]
            present = d[s.numeric].notna()
            y = (mask & present).to_numpy().ravel()
            ok = present.to_numpy().ravel()
            scores = A.detector_scores(d, s)
            rules = RuleRegistry(s).range_violations(d)
            preds = {"IQR": scores["IQR"] > 1.5, "MAD": scores["MAD"] > 3,
                     "IsolationForest": scores["IsolationForest"].ge(scores["IsolationForest"].stack().quantile(0.95)),
                     "Rules(range)": rules}
            for name, pred in preds.items():
                p = pred.to_numpy().ravel()[ok]
                yy = y[ok]
                sc = (scores[name].to_numpy().ravel()[ok] if name in scores else p.astype(float))
                sc = np.nan_to_num(sc)
                rows.append({"condition": c, "seed": seed, "detector": name,
                             "precision": precision_score(yy, p, zero_division=0),
                             "recall": recall_score(yy, p, zero_division=0),
                             "f1": f1_score(yy, p, zero_division=0),
                             "auc_pr": average_precision_score(yy, sc) if yy.any() else np.nan,
                             "base_rate": float(yy.mean())})
    _save(pd.DataFrame(rows), S, "E2_detection.csv")
    print("[E2] detection written")


# ============================================================================ E6 order sensitivity
def stage_order(S: Setup):
    rows = []
    env = S.env("main")
    for c, acts in ORDER_SETS.items():
        if c not in conditions_for(S.schema, TRAIN_CONDITIONS):
            continue
        for seed in S.cfg.test_seeds:
            inst = S.instance("test", c, 0.10, 80_000 + seed)
            for perm in itertools.permutations(acts):
                df, trace, _, _ = run_episode(env, inst, make_sequence(perm))
                e = evaluate(df, inst, S.schema, S.sd)
                rows.append({"condition": c, "seed": seed, "order": "-".join(map(str, perm)),
                             "executed": "-".join(map(str, trace)), **e})
    out = pd.DataFrame(rows)
    _save(out, S, "E6_order_sensitivity.csv")
    if len(out):
        summ = out.groupby(["condition", "seed"])["repair_score"].agg(["min", "max", "mean", "std"]).reset_index()
        summ["range"] = summ["max"] - summ["min"]
        _save(summ, S, "E6_order_summary.csv")
    print("[E6] order sensitivity written")


# ============================================================================ sequence search
def stage_search(S: Setup):
    env = S.env("main")
    val = S.val_pool()
    t0 = time.time()
    c = S.cfg
    kw = dict(max_len=c.search_len, beam=c.search_beam, top_k=c.search_topk, horizon=c.search_horizon)
    sig = {"search_len": c.search_len, "beam": c.search_beam, "horizon": c.search_horizon, "topk": c.search_topk,
           "mode": c.mode, "val_split": "probe/tune"}
    path = os.path.join(S.out, "search_sequences.json")
    if os.path.exists(path):  # resume support: reuse a finished search with the same settings
        with open(path) as f:
            prev = json.load(f)
        if prev.get("signature") == sig:
            print(f"[search] already done with these settings, reusing {path}")
            return prev
    res = {"search_len": c.search_len, "beam": c.search_beam, "horizon": c.search_horizon, "signature": sig}
    res["best_fixed_proxy"] = list(select_best_sequence(env, val, proxy_score, **kw))
    env.use_utility = False  # truth-scored searches do not need the utility probe
    res["best_fixed_truth"] = list(select_best_sequence(env, val, truth_score(S.sd), **kw))
    res["condition_specific"] = {}
    for inst in val:
        res["condition_specific"][inst.condition] = list(select_best_sequence(env, [inst], truth_score(S.sd), **kw))
    env.use_utility = True
    res["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(S.out, "search_sequences.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[search] best fixed (truth) = {res['best_fixed_truth']}, (proxy) = {res['best_fixed_proxy']}")
    return res


# ============================================================================ training
def _weight_signature(cfg: RunConfig) -> dict:
    return {"grid": cfg.weight_grid, "episodes": cfg.weight_episodes, "seed": cfg.weight_seed,
            "mode": cfg.mode, "rows": cfg.rows_per_instance, "pool": cfg.train_pool, "val_split": "probe/tune"}


def weight_trial(args):
    cfg, i, w, load_kw = args
    S = setup(cfg, **load_kw)
    env = S.env("main", cfg.weight_seed, weights=w)
    pool = S.train_pool(cfg.weight_seed)
    val = S.val_pool()
    agent = _make_agent("dqn", cfg.weight_seed, cfg.weight_episodes)
    rng = np.random.default_rng(cfg.weight_seed)
    t0 = time.time()
    for _ in range(cfg.weight_episodes):
        run_episode(env, pool[int(rng.integers(len(pool)))], lambda o, m, e: agent.act(o, m), learn=agent.observe)
    rows = []
    for vi in val:
        df, _, _, _ = run_episode(env, vi, lambda o, m, e: agent.act(o, m, greedy=True))
        rows.append(evaluate(df, vi, S.schema, S.sd))
    r = pd.DataFrame(rows)
    out = {"candidate": i, **{f"w_{k}": v for k, v in w.items()},
           "val_J": float(r["J"].mean()), "val_repair_score": float(r["repair_score"].mean()),
           "val_false_mod_rate": float(r["false_mod_rate"].mean()), "val_retention": float(r["retention"].mean()),
           "seconds": round(time.time() - t0, 1)}
    print(f"[weights] candidate {i} {w}: validation J {out['val_J']:.3f}")
    return out


def stage_verdict(S: Setup):
    """Recompute the hypothesis verdicts from saved test results (no training or evaluation)."""
    res = pd.read_csv(os.path.join(S.out, "E5_test_results.csv"))
    verdict = hypothesis_verdicts(res)
    with open(os.path.join(S.out, "H1_verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)
    print(json.dumps(verdict, indent=2))
    return verdict


def stage_weights(S: Setup, load_kw=None):
    """Choose the reward weights on VALIDATION data only. Each candidate trains one short DQN run
    (seed not used for reported results); the candidate with the best mean validation J is kept
    and then fixed for all training runs. The test pool is never used here."""
    load_kw = load_kw or {}
    cfg = S.cfg
    sig = _weight_signature(cfg)
    path = os.path.join(S.out, "reward_weights.json")
    if os.path.exists(path):
        with open(path) as f:
            prev = json.load(f)
        if prev.get("signature") == sig:
            print(f"[weights] already chosen with these settings: {prev['weights']}")
            return prev
    jobs = [(cfg, i, w, load_kw) for i, w in enumerate(cfg.weight_grid)]
    if cfg.jobs > 1:
        import multiprocessing as mp
        method = os.environ.get("CLEANPOLICY_MP") or ("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with get_context(method).Pool(cfg.jobs) as p:
            rows = p.map(weight_trial, jobs)
    else:
        rows = [weight_trial(j) for j in jobs]
    tab = pd.DataFrame(rows).sort_values("candidate")
    _save(tab, S, "E0_weight_selection.csv")
    best = tab.loc[tab["val_J"].idxmax()]
    res = {"weights": cfg.weight_grid[int(best["candidate"])], "val_J": float(best["val_J"]), "signature": sig}
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[weights] chosen on validation: {res['weights']} (validation J {res['val_J']:.3f})")
    return res


def _make_agent(algo: str, seed: int, episodes: int):
    decay = int(episodes * 3 * 0.6)
    if algo == "tabular_q":
        return TabularQAgent(A.N_ACTIONS, eps_decay_steps=decay, seed=seed)
    cfg = DQNConfig(seed=seed, eps_decay_steps=decay, double=(algo == "double_dqn"),
                    dueling=(algo == "dueling_dqn"), warmup=min(200, episodes),
                    target_sync=200)
    return DQNAgent(len(OBS_NAMES), A.N_ACTIONS, cfg)


def train_one(args):
    cfg, algo, reward, seed, load_kw = args
    tag = f"{algo}__{reward}__seed{seed}"
    done_log = os.path.join(cfg.out_dir, cfg.dataset, "train_logs", tag + ".json")
    if os.path.exists(done_log):  # resume support: skip agents already trained with the same settings
        try:
            with open(done_log) as f:
                prev = json.load(f)
            cur_w = None
            wp = os.path.join(cfg.out_dir, cfg.dataset, "reward_weights.json")
            if os.path.exists(wp):
                with open(wp) as f:
                    cur_w = json.load(f)["weights"]
            if len(prev.get("episode", [])) == cfg.episodes and prev.get("weights") == cur_w:
                print(f"[train] {tag}: already trained ({cfg.episodes} episodes), skipping")
                return tag
        except (OSError, ValueError):
            pass
    S = setup(cfg, **load_kw)
    env = S.env(reward, seed)
    pool = S.train_pool(seed)
    val = S.val_pool()
    agent = _make_agent(algo, seed, cfg.episodes)
    rng = np.random.default_rng(seed)
    log = {"episode": [], "return": [], "length": [], "eval_episode": [], "eval_return": [], "eval_J_diag": []}
    t0 = time.time()
    pol = lambda o, m, e: agent.act(o, m)
    gpol = lambda o, m, e: agent.act(o, m, greedy=True)
    for ep in range(cfg.episodes):
        inst = pool[int(rng.integers(len(pool)))]
        _, trace, ret, _ = run_episode(env, inst, pol, learn=agent.observe)
        log["episode"].append(ep)
        log["return"].append(ret)
        log["length"].append(len(trace))
        if (ep + 1) % cfg.eval_every == 0 or ep == cfg.episodes - 1:
            rets, js = [], []
            for vi in val:
                df, _, r, _ = run_episode(env, vi, gpol)
                rets.append(r)
                js.append(evaluate(df, vi, S.schema, S.sd)["J"])  # diagnostic only, never used for selection
            log["eval_episode"].append(ep + 1)
            log["eval_return"].append(float(np.mean(rets)))
            log["eval_J_diag"].append(float(np.mean(js)))
    log["seconds"] = time.time() - t0
    log["weights"] = S.reward_weights()
    log["diag"] = agent.log
    if algo == "tabular_q":
        log["n_states"] = agent.n_states
    tag = f"{algo}__{reward}__seed{seed}"
    mdir = os.path.join(S.out, "models")
    ldir = os.path.join(S.out, "train_logs")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    if algo != "tabular_q":
        agent.save(os.path.join(mdir, tag + ".npz"))
    else:
        with open(os.path.join(mdir, tag + ".json"), "w") as f:
            json.dump({"|".join(map(str, k)): v.tolist() for k, v in agent.Q.items()}, f)
    with open(os.path.join(ldir, tag + ".json"), "w") as f:
        json.dump(log, f)
    print(f"[train] {tag}: {cfg.episodes} episodes in {log['seconds']:.0f}s, final eval return {log['eval_return'][-1]:.2f}")
    return tag


def stage_train(S: Setup, load_kw=None):
    load_kw = load_kw or {}
    cfg = S.cfg
    stage_weights(S, load_kw)
    jobs = [(cfg, a, "main", sd, load_kw) for a in cfg.algos for sd in cfg.seeds]
    jobs += [(cfg, "dqn", r, sd, load_kw) for r in cfg.reward_ablations for sd in cfg.ablation_seeds]
    if cfg.jobs > 1:
        import multiprocessing as mp
        # "fork" is fastest (Linux/macOS); Windows only supports "spawn"
        method = os.environ.get("CLEANPOLICY_MP") or ("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with get_context(method).Pool(cfg.jobs) as p:
            tags = p.map(train_one, jobs)
    else:
        tags = [train_one(j) for j in jobs]
    return tags


# ============================================================================ evaluation
def _load_policy(S: Setup, tag: str):
    mdir = os.path.join(S.out, "models")
    if tag.startswith("tabular_q"):
        with open(os.path.join(mdir, tag + ".json")) as f:
            table = json.load(f)
        agent = TabularQAgent(A.N_ACTIONS)
        for k, v in table.items():
            agent.Q[tuple(int(x) for x in k.split("|"))] = np.array(v)
        return lambda o, m, e: agent.act(o, m, greedy=True)
    agent = DQNAgent.load(os.path.join(mdir, tag + ".npz"))
    return lambda o, m, e: agent.act(o, m, greedy=True)


def stage_evaluate(S: Setup, seq: Optional[dict] = None):
    cfg, s = S.cfg, S.schema
    if seq is None:
        p = os.path.join(S.out, "search_sequences.json")
        seq = stage_search(S)
    env = S.env("main")
    policies = {
        "no_clean": no_clean, "random": make_random(0), "fixed_pipeline": make_sequence(FIXED_PIPELINE),
        "rule_based": rule_based, "greedy": greedy,
        "best_fixed_proxy": make_sequence(seq["best_fixed_proxy"]),
        "best_fixed_truth": make_sequence(seq["best_fixed_truth"]),
    }
    learned = {}
    for a in cfg.algos:
        for sd in cfg.seeds:
            tag = f"{a}__main__seed{sd}"
            if os.path.exists(os.path.join(S.out, "models", tag + (".json" if a == "tabular_q" else ".npz"))):
                learned.setdefault(a, []).append((sd, _load_policy(S, tag)))
    for r in cfg.reward_ablations:
        for sd in cfg.ablation_seeds:
            tag = f"dqn__{r}__seed{sd}"
            if os.path.exists(os.path.join(S.out, "models", tag + ".npz")):
                learned.setdefault(f"dqn[{r}]", []).append((sd, _load_policy(S, tag)))

    rows, sub_rows = [], []
    rules = RuleRegistry(s)
    pool = S.test_pool()
    oracle_budget = cfg.oracle_instances
    # resume support: every finished test instance is saved; a restart with the same settings skips it
    ck_dir = os.path.join(S.out, "eval_checkpoint")
    os.makedirs(ck_dir, exist_ok=True)
    sig = {"episodes": cfg.episodes, "seeds": cfg.seeds, "ablation_seeds": cfg.ablation_seeds,
           "test_seeds": cfg.test_seeds, "mode": cfg.mode, "algos": cfg.algos, "ablations": cfg.reward_ablations,
           "sequences": {k: seq[k] for k in ("best_fixed_proxy", "best_fixed_truth", "condition_specific")},
           "weights": S.reward_weights(), "eval_version": 2}
    sig_path = os.path.join(ck_dir, "signature.json")
    if not os.path.exists(sig_path) or json.load(open(sig_path)) != json.loads(json.dumps(sig)):
        for fn in os.listdir(ck_dir):
            os.remove(os.path.join(ck_dir, fn))
        with open(sig_path, "w") as f:
            json.dump(sig, f)
    for i, (split, inst) in enumerate(pool):
        ck = os.path.join(ck_dir, f"instance_{i:03d}.json")
        if os.path.exists(ck):
            with open(ck) as f:
                saved = json.load(f)
            rows.extend(saved["rows"])
            if saved["sub"]:
                sub_rows.append(pd.DataFrame(saved["sub"]))
            oracle_budget -= int(saved["used_oracle"])
            print(f"[evaluate] {split:16s} {inst.condition:22s} sev={inst.severity:.2f} (saved earlier)")
            continue
        n_rows_before, n_sub_before, used_oracle = len(rows), len(sub_rows), False
        base = {"split": split, "condition": inst.condition, "severity": inst.severity, "inst_seed": inst.seed,
                **{f"before_{k}": v for k, v in quality_after(inst.dirty, s, rules).items()}}
        run_list = [(n, 0, p) for n, p in policies.items()]
        cs = seq["condition_specific"].get(inst.condition)
        if cs is not None:
            run_list.append(("condition_specific", 0, make_sequence(cs)))
        for name, lst in learned.items():
            for sd, p in lst:
                run_list.append((name, sd, p))
        for name, sd, pol in run_list:
            df, trace, ret, dt = run_episode(env, inst, pol)
            e = {**evaluate(df, inst, s, S.sd), **{f"after_{k}": v for k, v in quality_after(df, s, rules).items()}}
            rows.append({**base, "method": name, "agent_seed": sd, "return": ret, "steps": len(trace) - (trace[-1] == A.STOP if trace else 0),
                         "seconds": dt, "trace": "-".join(map(str, trace)), **e})
            if s.subgroup_cols and split == "in_distribution" and inst.severity == 0.10:
                g = evaluate_subgroups(df, inst, s, S.sd)
                if len(g):
                    g.insert(0, "method", name)
                    g.insert(1, "agent_seed", sd)
                    g.insert(2, "condition", inst.condition)
                    sub_rows.append(g)
        if oracle_budget > 0 and inst.condition.startswith("mixed") and split == "in_distribution" and inst.severity == 0.10:
            oracle_budget -= 1
            used_oracle = True
            t0 = time.time()
            best = oracle_best(env, inst, S.sd, cfg.search_len, cfg.search_beam, cfg.search_horizon)
            df, trace, ret, _ = run_episode(env, inst, make_sequence(best))
            rows.append({**base, "method": "oracle_upper_bound", "agent_seed": 0, "return": ret, "steps": len(best),
                         "seconds": time.time() - t0, "trace": "-".join(map(str, best)), **evaluate(df, inst, s, S.sd),
                         **{f"after_{k}": v for k, v in quality_after(df, s, rules).items()}})
        new_sub = pd.concat(sub_rows[n_sub_before:], ignore_index=True).to_dict("records") if len(sub_rows) > n_sub_before else []
        with open(ck + ".tmp", "w") as f:
            json.dump({"rows": rows[n_rows_before:], "sub": new_sub, "used_oracle": used_oracle}, f, default=float)
        os.replace(ck + ".tmp", ck)
        print(f"[evaluate] {split:16s} {inst.condition:22s} sev={inst.severity:.2f} done")
    res = pd.DataFrame(rows)
    _save(res, S, "E5_test_results.csv")
    if sub_rows:
        _save(pd.concat(sub_rows, ignore_index=True), S, "E12_subgroups.csv")
    _summaries(S, res)
    stage_downstream(S, seq, learned)


def quality_after(df: pd.DataFrame, schema, rules: RuleRegistry) -> dict:
    """Observable data quality of a table: the five DQ dimension scores plus residual defect counts
    (missing cells, range/domain/cross-field rule violations, duplicate rows), as rates per row."""
    d = dq_dimensions(df, schema, rules)
    n = max(len(df), 1)
    viol = 0
    if schema.numeric:
        viol += int(rules.range_violations(df).values.sum())
    if schema.categorical:
        viol += int(rules.domain_violations(df).values.sum())
    viol += int(rules.cross_violations(df).sum())
    d["residual_missing_cells"] = int(df[schema.features].isna().sum().sum()) / n
    d["residual_rule_violations"] = viol / n
    d["residual_duplicate_rows"] = int(df.duplicated(subset=schema.features).sum()) / n
    return d


LEARNED = ("tabular_q", "dqn", "double_dqn", "dueling_dqn")
CONVENTIONAL = ("fixed_pipeline", "rule_based", "greedy", "best_fixed_proxy", "best_fixed_truth")


def _paired(res, m, comp, metric="repair_score"):
    r = res[res.method.isin([m, comp])].pivot_table(
        index=["split", "condition", "severity", "inst_seed"], columns="method", values=metric)
    if m not in r or comp not in r:
        return None
    d = (r[m] - r[comp]).dropna()
    mean, lo, hi = _boot_ci(d)
    return {"diff_mean": float(mean), "ci95": [float(lo), float(hi)], "n_pairs": int(len(d))}


def hypothesis_verdicts(res: pd.DataFrame) -> dict:
    """Hypothesis tests from the test results.

    h1 (primary hypothesis): DQN improves repair accuracy by at least 0.05 over the strongest tuned conventional baseline
    under held-out corruption conditions while preserving at least 98% of correct cells. 'Strongest' is
    the conventional method with the highest mean held-out repair accuracy (the conservative choice), and
    'at least 0.05' requires the lower end of the paired 95% CI to be >= 0.05.

    vs_searched_sequence (secondary): each learned policy against the best single fixed sequence found by
    search on validation data. 'Outperforms' means the paired 95% CI of the repair difference lies above
    zero, with preservation >= 0.98 and row retention no worse than the comparator by more than 0.01."""
    out = {"h1": {}, "vs_searched_sequence": {}}
    for m in [x for x in LEARNED if x in set(res.method)]:
        own = res[res.method == m]
        comp = res[res.method == "best_fixed_truth"]
        p = _paired(res, m, "best_fixed_truth")
        if p is not None:
            pres = float(own["preservation"].mean())
            ret_gap = float(own["retention"].mean() - comp["retention"].mean())
            p.update({"comparator": "best_fixed_truth", "preservation": pres, "retention_minus_comparator": ret_gap,
                      "supported": bool(p["ci95"][0] > 0 and pres >= 0.98 and ret_gap >= -0.01)})
            out["vs_searched_sequence"][m] = p
    held = res[res.split.astype(str).str.startswith("heldout")]
    conv = [c for c in CONVENTIONAL if c in set(held.method)]
    if conv:
        strongest = held[held.method.isin(conv)].groupby("method")["repair_score"].mean().idxmax()
        out["h1"]["strongest_conventional_heldout"] = strongest
        for m in [x for x in ("dqn", "double_dqn", "dueling_dqn") if x in set(held.method)]:
            p = _paired(held, m, strongest)
            if p is None:
                continue
            pres = float(held[held.method == m]["preservation"].mean())
            p.update({"comparator": strongest, "preservation": pres,
                      "supported": bool(p["ci95"][0] >= 0.05 and pres >= 0.98)})
            out["h1"][m] = p
    return out


def _boot_ci(x, n=1000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _summaries(S: Setup, res: pd.DataFrame):
    out = []
    for (split, method), g in res.groupby(["split", "method"]):
        row = {"split": split, "method": method, "n": len(g)}
        for m in ["repair_score", "error_reduction", "J", "false_mod_rate", "retention", "dup_recall", "mae_sd", "steps", "seconds"]:
            mean, lo, hi = _boot_ci(g[m].to_numpy(dtype=float))
            row[m], row[m + "_lo"], row[m + "_hi"] = mean, lo, hi
        out.append(row)
    summ = pd.DataFrame(out)
    _save(summ, S, "E5_summary.csv")
    _action_sequences(S, res)
    _before_after_and_severity(S, res)
    # E15 headroom: condition-specific minus best global fixed sequence, paired by instance
    piv = res.pivot_table(index=["split", "condition", "severity", "inst_seed"], columns="method", values="J")
    if {"condition_specific", "best_fixed_truth"} <= set(piv.columns):
        h = (piv["condition_specific"] - piv["best_fixed_truth"]).rename("headroom").reset_index()
        _save(h, S, "E15_headroom.csv")
        hs = h.groupby("condition")["headroom"].apply(lambda x: pd.Series(_boot_ci(x), index=["mean", "lo", "hi"])).unstack().reset_index()
        _save(hs, S, "E15_headroom_summary.csv")
    verdict = hypothesis_verdicts(res)
    with open(os.path.join(S.out, "H1_verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)


DQ_COLS = ["completeness", "validity", "consistency", "uniqueness", "plausibility",
           "residual_missing_cells", "residual_rule_violations", "residual_duplicate_rows"]


def _before_after_and_severity(S: Setup, res: pd.DataFrame):
    """Data quality before vs after each method (E3b), and repair by corruption severity (E10b)."""
    if f"after_{DQ_COLS[0]}" in res.columns:
        ind = res[res.split == "in_distribution"]
        first = ind.drop_duplicates(["condition", "severity", "inst_seed"])
        rows = [{"table": "corrupted (before cleaning)", "method": "before", "n": len(first),
                 **{c: float(first[f"before_{c}"].mean()) for c in DQ_COLS}}]
        for m, g in ind.groupby("method"):
            rows.append({"table": "after cleaning", "method": m, "n": len(g),
                         **{c: float(g[f"after_{c}"].mean()) for c in DQ_COLS}})
        _save(pd.DataFrame(rows), S, "E3b_dq_before_after.csv")
    out = []
    sev = res[res.split.isin(["in_distribution", "heldout_severity"])]
    for (m, v), g in sev.groupby(["method", "severity"]):
        row = {"method": m, "severity": v, "n": len(g)}
        for k in ["repair_score", "error_reduction", "false_mod_rate", "J"]:
            mean, lo, hi = _boot_ci(g[k].to_numpy(dtype=float))
            row[k], row[k + "_lo"], row[k + "_hi"] = mean, lo, hi
        out.append(row)
    if out:
        _save(pd.DataFrame(out).sort_values(["method", "severity"]), S, "E10b_severity.csv")


def _action_sequences(S: Setup, res: pd.DataFrame):
    """Behaviour analysis: which action each learned policy takes at each step, per error condition."""
    rows = []
    for (method, cond), g in res[res.method.isin(["tabular_q", "dqn", "double_dqn", "dueling_dqn"])].groupby(["method", "condition"]):
        traces = [str(t).split("-") for t in g["trace"] if isinstance(t, str) and t]
        for tr in traces:
            for step, a in enumerate(tr, 1):
                rows.append({"method": method, "condition": cond, "step": step, "action": A.ACTION_NAMES[int(a)]})
    if not rows:
        return
    d = pd.DataFrame(rows)
    freq = d.groupby(["method", "condition", "step", "action"]).size().rename("count").reset_index()
    freq["share"] = freq["count"] / freq.groupby(["method", "condition", "step"])["count"].transform("sum")
    _save(freq, S, "E9_action_sequences.csv")
    top = (res[res.method.isin(["dqn", "double_dqn", "dueling_dqn", "tabular_q"])]
           .groupby(["method", "condition"])["trace"]
           .agg(lambda t: t.value_counts().index[0] if len(t) else "")
           .reset_index().rename(columns={"trace": "most_common_sequence"}))
    top["most_common_sequence"] = top["most_common_sequence"].map(
        lambda t: " -> ".join(A.ACTION_NAMES[int(x)] for x in str(t).split("-") if x != ""))
    _save(top, S, "E9_typical_sequences.csv")


def stage_downstream(S: Setup, seq: dict, learned: dict):
    """E5 utility: clean a corrupted training sample with each method, fit LR / RF, score on the clean test split."""
    s, cfg = S.schema, S.cfg
    rows = []
    env = S.env("main")
    test = S.ds.part("test")
    methods = {"no_clean": no_clean, "fixed_pipeline": make_sequence(FIXED_PIPELINE), "rule_based": rule_based,
               "best_fixed_truth": make_sequence(seq["best_fixed_truth"])}
    for name in ("dqn", "double_dqn"):
        if learned.get(name):
            methods[name] = learned[name][0][1]
    if learned.get("dqn[util_only]"):
        methods["dqn[util_only]"] = learned["dqn[util_only]"][0][1]
    clean_ref = sample_rows(S.ds.part("train"), cfg.downstream_rows, np.random.default_rng(5))
    for kind in ("lr", "rf"):
        rows.append({"condition": "clean_reference", "method": "clean_reference", "model": kind,
                     **downstream(clean_ref, test, s, kind)})
    for c in conditions_for(s, ["mixed_spike_missing", "mixed_cat_missing", "mixed_dup_noise"]):
        inst = S.corruptor.corrupt(clean_ref, c, 0.10, 90_000)
        for name, pol in methods.items():
            df, _, _, _ = run_episode(env, inst, pol)
            for kind in ("lr", "rf"):
                rows.append({"condition": c, "method": name, "model": kind, **downstream(df, test, s, kind),
                             "repair_score": evaluate(df, inst, s, S.sd)["repair_score"]})
    _save(pd.DataFrame(rows), S, "E5_downstream.csv")
    print("[E5] downstream utility written")


# ============================================================================ transfer (E11)
def stage_transfer(S_paired: Setup, model_paths: Dict[str, str]):
    """Frozen policies (e.g. trained on Adult) on a dataset with REAL errors and a clean version."""
    from .corruption import CorruptedInstance, Truth
    s = S_paired.schema
    ref = S_paired.ds.reference
    dirty = S_paired.ds.raw.loc[ref.index, s.features + [s.target]].copy()
    mask = pd.DataFrame(False, index=ref.index, columns=s.features)
    for c in s.features:
        a, b = dirty[c], ref[c]
        mask[c] = ~((a == b) | (a.isna() & b.isna()))
    inst = CorruptedInstance(dirty=dirty, _truth=Truth(clean=ref[s.features + [s.target]], mask=mask),
                             condition="native_errors", severity=float(mask.values.mean()), seed=0, partition="all")
    env = S_paired.env("main")
    pols = {"no_clean": no_clean, "fixed_pipeline": make_sequence(FIXED_PIPELINE), "rule_based": rule_based}
    for name, p in model_paths.items():
        agent = DQNAgent.load(p)
        pols[name] = (lambda ag: (lambda o, m, e: ag.act(o, m, greedy=True)))(agent)
    rows = []
    for name, pol in pols.items():
        df, trace, ret, dt = run_episode(env, inst, pol)
        rows.append({"method": name, "trace": "-".join(map(str, trace)), "seconds": dt,
                     **evaluate(df, inst, s, S_paired.sd)})
    _save(pd.DataFrame(rows), S_paired, "E11_transfer.csv")
    print("[E11] transfer written")
