"""Command line:  python -m cleanpolicy <command> [options]

Commands
  gates      toy-task check that every agent learns (G3a)            -- seconds
  profile    E1   source profiling and rule catalog
  detect     E2   detector comparison
  order      E6   cleaning-order sensitivity
  search          choose best fixed / condition-specific sequences on validation
  weights         choose the reward weights on validation data
  train      E7-E9 train RL agents (+ reward ablations)
  evaluate   E3-E5, E10, E12, E15 test every method on held-out instances
  plots           make all charts
  all             everything above, in order
  demo            clean one held-out dataset step by step with a trained agent
  transfer   E11  frozen agent on a real-error dataset (dirty.csv + clean.csv)

Examples
  python -m cleanpolicy all --dataset bc --mode quick
  python -m cleanpolicy all --dataset adult --jobs 4
  python -m cleanpolicy demo --dataset adult --model results/adult/models/dqn__main__seed0.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")


def _cfg(a):
    from .config import preset
    return preset(a.mode, dataset=a.dataset, data_dir=a.data_dir, out_dir=a.out_dir, jobs=a.jobs,
                  episodes=a.episodes, seeds=a.seeds)


def cmd_gates(a):
    from .agents.dqn import DQNAgent, DQNConfig
    from .agents.tabular import TabularQAgent
    from .toy import train_toy
    ok = True
    for name, ag in [("tabular_q", TabularQAgent(13, eps_decay_steps=600)),
                     ("dqn", DQNAgent(19, 13, DQNConfig(eps_decay_steps=600, warmup=64, target_sync=100))),
                     ("double_dqn", DQNAgent(19, 13, DQNConfig(eps_decay_steps=600, warmup=64, target_sync=100, double=True))),
                     ("dueling_dqn", DQNAgent(19, 13, DQNConfig(eps_decay_steps=600, warmup=64, target_sync=100, dueling=True)))]:
        _, ev = train_toy(ag, 400)
        passed = ev >= 2.9
        ok &= passed
        print(f"  G3a toy task  {name:12s} greedy return {ev:.2f} / 3.00  {'PASS' if passed else 'FAIL'}")
    return 0 if ok else 1


def cmd_demo(a):
    import numpy as np
    from . import actions as A
    from .agents.dqn import DQNAgent
    from .env import OBS_NAMES
    from .evaluator import evaluate
    from .experiments import setup
    from .quality.profile import dq_dimensions
    S = setup(_cfg(a))
    cond = a.condition or ("mixed_cat_missing" if S.schema.categorical else "mixed_spike_missing")
    inst = S.instance("test", cond, a.severity, 4242)
    agent = DQNAgent.load(a.model)
    env = S.env("main")
    obs, info = env.reset(inst)
    print(f"\nDataset: {S.schema.name} | condition: {cond} | severity {a.severity:.0%} | rows {len(inst.dirty)}")
    print("Before:", {k: round(v, 3) for k, v in dq_dimensions(env.df, S.schema).items()})
    done, step = False, 0
    while not done:
        q = agent.q_values(obs)
        act = agent.act(obs, info["mask"], greedy=True)
        valid = np.flatnonzero(info["mask"])
        top = valid[np.argsort(q[valid])[::-1][:3]]
        seen = ", ".join(f"{OBS_NAMES[i]}={obs[i]:.2f}" for i in range(9) if obs[i] > 0)
        print(f"\nStep {step + 1}: sees [{seen or 'no defects flagged'}]")
        print("   top choices: " + ", ".join(f"{A.ACTION_NAMES[i]} (Q={q[i]:.2f})" for i in top))
        obs, r, done, _, info = env.step(act)
        d = info.get("diff", {})
        print(f"   -> {A.ACTION_NAMES[act]}  reward={r:+.2f}  changed: {d}")
        step += 1
    print("\nAfter: ", {k: round(v, 3) for k, v in dq_dimensions(env.df, S.schema).items()})
    e = evaluate(env.df, inst, S.schema, S.sd)
    print("True result (answer key):", {k: round(e[k], 3) for k in ["repair_score", "false_mod_rate", "retention", "J"]})


def main(argv=None):
    p = argparse.ArgumentParser(prog="cleanpolicy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["gates", "profile", "detect", "order", "search", "weights", "train", "evaluate", "verdict",
                                       "plots", "all", "demo", "transfer"])
    p.add_argument("--dataset", default="bc", choices=["bc", "adult", "paired"])
    p.add_argument("--mode", default="full", choices=["full", "quick"])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--jobs", type=int, default=None, help="parallel training processes")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--model", default=None, help="trained .npz model (demo/transfer)")
    p.add_argument("--condition", default=None)
    p.add_argument("--severity", type=float, default=0.10)
    p.add_argument("--dirty", default=None, help="dirty.csv (transfer)")
    p.add_argument("--clean", default=None, help="clean.csv (transfer)")
    a = p.parse_args(argv)

    if a.command == "gates":
        return cmd_gates(a)
    if a.command == "demo":
        if not a.model:
            p.error("--model is required for demo")
        return cmd_demo(a)

    from . import experiments as E
    from .plots import all_plots
    t0 = time.time()
    if a.command == "transfer":
        if not (a.dirty and a.clean and a.model):
            p.error("transfer needs --dirty, --clean and --model")
        cfg = _cfg(a)
        cfg.dataset = "paired"
        S = E.setup(cfg, dirty_csv=a.dirty, clean_csv=a.clean)
        E.stage_transfer(S, {os.path.basename(a.model).replace(".npz", ""): a.model})
        return 0
    cfg = _cfg(a)
    if a.command == "verdict":   # works from saved results only; no data download needed
        res = E.pd.read_csv(os.path.join(cfg.out_dir, cfg.dataset, "E5_test_results.csv"))
        v = E.hypothesis_verdicts(res)
        with open(os.path.join(cfg.out_dir, cfg.dataset, "H1_verdict.json"), "w") as f:
            E.json.dump(v, f, indent=2)
        print(E.json.dumps(v, indent=2))
        return 0
    S = E.setup(cfg)
    stages = {
        "profile": lambda: E.stage_profile(S), "detect": lambda: E.stage_detect(S),
        "order": lambda: E.stage_order(S), "search": lambda: E.stage_search(S),
        "weights": lambda: E.stage_weights(S),
        "train": lambda: E.stage_train(S), "evaluate": lambda: E.stage_evaluate(S),
        "plots": lambda: all_plots(S.out),
    }
    if a.command == "all":
        if cmd_gates(a) != 0:
            print("Toy-task gate failed: fix the learning code before running experiments.")
            return 1
        for name in ["profile", "detect", "order", "search", "weights", "train", "evaluate", "plots"]:
            print(f"\n=== {name} ===")
            stages[name]()
    else:
        stages[a.command]()
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {S.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
