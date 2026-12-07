"""Tests for the frozen contracts: leakage, corruption, actions, environment, agents, evaluator.

Run:  python -m pytest -q
"""
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

from cleanpolicy import actions as A
from cleanpolicy.agents.dqn import DQNAgent, DQNConfig, masked_max_target
from cleanpolicy.agents.tabular import TabularQAgent
from cleanpolicy.corruption import TRAIN_CONDITIONS, Corruptor, conditions_for
from cleanpolicy.datasets import load_dataset
from cleanpolicy.env import OBS_DIM, CleaningEnv, UtilityProbe
from cleanpolicy.evaluator import evaluate
from cleanpolicy.toy import train_toy


@pytest.fixture(scope="module")
def bc():
    return load_dataset("bc")


@pytest.fixture(scope="module")
def adult(tmp_path_factory):
    from tests.make_adult_fixture import write_fixture
    d = tmp_path_factory.mktemp("data")
    write_fixture(str(d / "raw" / "adult"), n=1500)
    return load_dataset("adult", data_dir=str(d))


# ------------------------------------------------------------------ datasets and leakage
@pytest.mark.parametrize("name", ["bc", "adult"])
def test_splits_disjoint_and_complete(name, bc, adult):
    ds = bc if name == "bc" else adult
    tr, va, te = (set(ds.splits[k]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == len(ds.reference)


@pytest.mark.parametrize("name", ["bc", "adult"])
def test_no_duplicate_entities_across_splits(name, bc, adult):
    ds = bc if name == "bc" else adult
    f = ds.schema.features + [ds.schema.target]
    keys = {k: set(map(tuple, ds.part(k)[f].astype(str).to_numpy())) for k in ("train", "val", "test")}
    assert not (keys["train"] & keys["test"]) and not (keys["train"] & keys["val"])


def test_adult_parsing(adult):
    s = adult.schema
    assert set(adult.reference[s.target].unique()) <= {">50K", "<=50K"}  # '.' reconciled
    assert adult.reference[s.features].isna().sum().sum() == 0              # native missing removed
    assert adult.raw["workclass"].isna().sum() > 0                          # but kept in raw (E1)
    assert "fnlwgt" not in s.features


def test_splits_deterministic():
    a, b = load_dataset("bc", seed=0), load_dataset("bc", seed=0)
    for k in a.splits:
        assert np.array_equal(a.splits[k], b.splits[k])


# ------------------------------------------------------------------ corruption
@pytest.mark.parametrize("sev", [0.05, 0.10, 0.20])
def test_corruption_rate_matches_target(bc, sev):
    c = Corruptor(bc.schema, bc.part("train"))
    inst = c.corrupt(bc.part("train"), "missing", sev, 1)
    rate = inst._truth.mask.values.mean()
    assert abs(rate - sev) < 0.01


def test_corruption_deterministic(bc):
    c = Corruptor(bc.schema, bc.part("train"))
    a = c.corrupt(bc.part("train"), "mixed_dup_noise", 0.1, 7)
    b = c.corrupt(bc.part("train"), "mixed_dup_noise", 0.1, 7)
    pd.testing.assert_frame_equal(a.dirty, b.dirty)


def test_target_never_corrupted(adult):
    c = Corruptor(adult.schema, adult.part("train"))
    for cond in conditions_for(adult.schema, TRAIN_CONDITIONS):
        inst = c.corrupt(adult.part("train"), cond, 0.2, 3)
        orig = inst._truth.clean.index
        assert (inst.dirty.loc[orig, "income"] == inst._truth.clean["income"]).all()
        assert "income" not in inst._truth.mask.columns


def test_duplicates_have_lineage(bc):
    c = Corruptor(bc.schema, bc.part("train"))
    inst = c.corrupt(bc.part("train"), "duplicates", 0.1, 2)
    assert len(inst._truth.dup_pairs) > 0
    assert set(inst._truth.dup_pairs) <= set(inst.dirty.index)


# ------------------------------------------------------------------ actions
def test_actions_never_touch_target_and_audit(adult):
    s = adult.schema
    from cleanpolicy.quality.rules import RuleRegistry
    ctx = A.Context(s, RuleRegistry(s))
    c = Corruptor(s, adult.part("train"))
    inst = c.corrupt(adult.part("train"), "mixed_cat_missing", 0.2, 5)
    for a in range(12):
        out = A.apply_action(a, inst.dirty, ctx)
        common = out.index
        assert (out.loc[common, "income"] == inst.dirty.loc[common, "income"]).all(), A.ACTION_NAMES[a]
        d = A.diff_stats(inst.dirty, out, s)
        assert d["rows_removed"] >= 0


def test_imputation_fills_all_missing(bc):
    s = bc.schema
    from cleanpolicy.quality.rules import RuleRegistry
    ctx = A.Context(s, RuleRegistry(s))
    inst = Corruptor(s, bc.part("train")).corrupt(bc.part("train"), "missing", 0.1, 1)
    out = A.apply_action(0, inst.dirty, ctx)
    assert out[s.numeric].isna().sum().sum() == 0
    d = A.diff_stats(inst.dirty, out, s)
    assert d["overwritten"] == 0 and d["filled"] > 0


def test_masks_respect_applicability(bc):
    s = bc.schema
    from cleanpolicy.quality.rules import RuleRegistry
    ctx = A.Context(s, RuleRegistry(s))
    clean = bc.part("train")
    m = A.action_mask(clean, ctx, [0] * A.N_ACTIONS)
    assert not m[0] and not m[1]        # nothing missing
    assert not m[2] and not m[7]        # no categorical columns in BC
    assert not m[8]                     # no linked pair in BC
    assert m[A.STOP]
    used = [0] * A.N_ACTIONS
    used[4] = A.MAX_USES
    assert not A.action_mask(clean, ctx, used)[4]


# ------------------------------------------------------------------ environment
def _env(ds, reward="main"):
    return CleaningEnv(ds.schema, UtilityProbe(ds.schema, ds.part("val")), ds.train_sd(), reward)


def test_env_api_and_observation_bounds(bc):
    env = _env(bc)
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "mixed_spike_missing", 0.1, 1)
    obs, info = env.reset(inst)
    assert obs.shape == (OBS_DIM,) and np.all((obs >= 0) & (obs <= 1))
    done, steps = False, 0
    while not done:
        a = int(np.flatnonzero(info["mask"][:A.STOP])[0]) if info["mask"][:A.STOP].any() else A.STOP
        obs, r, done, trunc, info = env.step(a)
        assert np.isfinite(r) and np.all((obs >= 0) & (obs <= 1))
        steps += 1
    assert steps <= env.H


def test_invalid_action_penalised_and_state_unchanged(bc):
    env = _env(bc)
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "noise", 0.1, 1)
    obs, info = env.reset(inst)
    invalid = int(np.flatnonzero(~info["mask"])[0])
    before = env.df
    obs2, r, done, _, info2 = env.step(invalid)
    assert r == -1.0 and info2["invalid"] and env.df is before and env.t == 0


def test_main_reward_never_reads_truth(bc, monkeypatch):
    env = _env(bc, "main")
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "missing", 0.1, 1)
    import cleanpolicy.env as E
    monkeypatch.setattr(E, "evaluate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("truth read")))
    obs, info = env.reset(inst)
    env.step(0)  # must not call the evaluator


def test_stop_terminates(bc):
    env = _env(bc)
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "missing", 0.1, 1)
    env.reset(inst)
    _, r, done, _, _ = env.step(A.STOP)
    assert done and r == 0.0


# ------------------------------------------------------------------ agents
def test_masked_bellman_target_ignores_invalid_actions():
    q_next = np.array([[10.0, 1.0, 2.0], [0.0, 5.0, 9.0]])
    mask = np.array([[False, True, True], [True, True, False]])
    assert np.allclose(masked_max_target(q_next, mask), [2.0, 5.0])
    q_online = np.array([[0.0, 3.0, 1.0], [9.0, 0.0, 99.0]])
    # Double DQN: argmax by online among valid, value by target net
    assert np.allclose(masked_max_target(q_next, mask, q_online), [1.0, 0.0])


def test_dqn_acts_only_valid():
    ag = DQNAgent(OBS_DIM, A.N_ACTIONS, DQNConfig(seed=0))
    m = np.zeros(A.N_ACTIONS, dtype=bool)
    m[[3, 12]] = True
    for g in (True, False):
        for _ in range(50):
            assert ag.act(np.random.rand(OBS_DIM), m, greedy=g) in (3, 12)


def test_gradients_match_finite_differences():
    for dueling in (False, True):
        ag = DQNAgent(5, 4, DQNConfig(hidden=8, dueling=dueling, seed=1))
        x = np.random.default_rng(0).normal(size=(3, 5))
        w = np.random.default_rng(1).normal(size=(3, 4))
        q = ag.q.forward(x, cache=True)
        g = ag.q.backward(w)
        k = "W0"
        i, j = 1, 2
        eps = 1e-5
        ag.q.params[k][i, j] += eps
        lp = (ag.q.forward(x) * w).sum()
        ag.q.params[k][i, j] -= 2 * eps
        lm = (ag.q.forward(x) * w).sum()
        ag.q.params[k][i, j] += eps
        assert abs((lp - lm) / (2 * eps) - g[k][i, j]) < 1e-4


@pytest.mark.parametrize("kind", ["tabular", "dqn", "double", "dueling"])
def test_agents_solve_toy_task(kind):
    if kind == "tabular":
        ag = TabularQAgent(13, eps_decay_steps=600)
    else:
        ag = DQNAgent(19, 13, DQNConfig(eps_decay_steps=600, warmup=64, target_sync=100,
                                        double=kind == "double", dueling=kind == "dueling"))
    _, ev = train_toy(ag, 400)
    assert ev >= 2.9


def test_save_load_roundtrip(tmp_path):
    ag = DQNAgent(OBS_DIM, A.N_ACTIONS, DQNConfig(seed=3, double=True))
    p = str(tmp_path / "m.npz")
    ag.save(p)
    ag2 = DQNAgent.load(p)
    x = np.random.rand(OBS_DIM)
    assert np.allclose(ag.q_values(x), ag2.q_values(x)) and ag2.cfg.double


# ------------------------------------------------------------------ evaluator
def test_evaluator_perfect_and_none(bc):
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "noise", 0.1, 1)
    sd = bc.train_sd()
    perfect = evaluate(inst._truth.clean, inst, bc.schema, sd)
    assert perfect["repair_score"] == 1.0 and perfect["false_mod_rate"] == 0.0
    none = evaluate(inst.dirty, inst, bc.schema, sd)
    assert none["repair_score"] < 0.2 and none["false_mod_rate"] == 0.0


def test_evaluator_counts_deleted_rows_as_unrepaired(bc):
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "missing", 0.1, 1)
    sd = bc.train_sd()
    fixed = inst._truth.clean.copy()
    bad_rows = inst._truth.mask.any(axis=1)
    dropped = fixed[~bad_rows]
    e = evaluate(dropped, inst, bc.schema, sd)
    assert e["repair_score"] == 0.0 and e["retention"] < 1.0


def test_error_reduction_bounds(bc):
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "mixed_spike_missing", 0.1, 1)
    sd = bc.train_sd()
    assert evaluate(inst._truth.clean, inst, bc.schema, sd)["error_reduction"] == 1.0
    assert evaluate(inst.dirty, inst, bc.schema, sd)["error_reduction"] == 0.0


def test_conditions_deduplicated_for_numeric_only(bc):
    conds = conditions_for(bc.schema, TRAIN_CONDITIONS)
    assert "categorical" not in conds and "mixed_cat_missing" not in conds
    assert len(conds) == len(set(conds))


def test_fixing_flagged_spikes_is_not_penalised(bc):
    env = _env(bc)
    inst = Corruptor(bc.schema, bc.part("train")).corrupt(bc.part("train"), "noise", 0.1, 1)
    env.reset(inst)
    before = env.df
    _, _, _, _, info = env.step(4)  # clip 3*IQR mostly rewrites flagged spikes
    d = info["diff"]
    assert d["overwritten"] > 0 and d["changed_clean_looking"] < d["overwritten"]


def test_clipping_keeps_codes_and_zero_inflated_values(adult):
    s = adult.schema
    from cleanpolicy.quality.rules import RuleRegistry
    ctx = A.Context(s, RuleRegistry(s))
    df = adult.part("train").copy()
    df["capital-gain"] = 0.0
    df.iloc[:40, df.columns.get_loc("capital-gain")] = np.linspace(2000, 15000, 40).round()
    df.iloc[0, df.columns.get_loc("education-num")] = 1.0
    for a in (4, 5):
        out = A.apply_action(a, df, ctx)
        assert (out["education-num"] == df["education-num"]).all()
        assert (out["capital-gain"] == df["capital-gain"]).all()
    spiked = df.copy()
    spiked.iloc[50, spiked.columns.get_loc("capital-gain")] = 1e7
    out = A.apply_action(4, spiked, ctx)
    assert out["capital-gain"].iloc[50] < 1e7
    assert (out["capital-gain"].drop(out.index[50]) == spiked["capital-gain"].drop(spiked.index[50])).all()


def test_env_uses_given_reward_weights(bc):
    w = {"q": 0.0, "u": 0.0, "l": 0.0, "c": 1.0}
    env = CleaningEnv(bc.schema, UtilityProbe(bc.schema, bc.part("val")), bc.train_sd(), "main", weights=w)
    assert env.weights == w
    c = Corruptor(bc.schema, bc.part("train"))
    obs, info = env.reset(c.corrupt(bc.part("train"), "missing", 0.1, 3))
    a = int(np.flatnonzero(info["mask"])[0])
    _, r, _, _, _ = env.step(a)
    assert r == pytest.approx(-1.0)


def test_quality_after_counts_residual_defects(bc):
    from cleanpolicy.experiments import quality_after
    from cleanpolicy.quality.rules import RuleRegistry
    s = bc.schema
    rules = RuleRegistry(s)
    clean = bc.part("train").reset_index(drop=True)
    q0 = quality_after(clean, s, rules)
    assert q0["residual_missing_cells"] == 0 and q0["residual_duplicate_rows"] == 0
    dirty = pd.concat([clean, clean.iloc[:10]], ignore_index=True)
    dirty.loc[0, s.numeric[0]] = np.nan
    q1 = quality_after(dirty, s, rules)
    assert q1["residual_missing_cells"] > 0 and q1["residual_duplicate_rows"] > 0
    assert q1["completeness"] < 1 and q1["uniqueness"] < 1


@pytest.mark.parametrize("name", ["bc", "adult"])
def test_validation_halves_disjoint_and_separate_from_train_and_test(name, bc, adult):
    ds = {"bc": bc, "adult": adult}[name]
    probe, tune = set(ds.part("val_probe").index), set(ds.part("val_tune").index)
    val = set(ds.part("val").index)
    assert probe and tune and not (probe & tune) and (probe | tune) == val
    assert not (val & set(ds.part("train").index)) and not (val & set(ds.part("test").index))
    for half in ("val_probe", "val_tune"):
        assert ds.part(half)[ds.schema.target].nunique() == 2


def test_tuning_tables_never_use_reward_probe_rows(bc, tmp_path):
    from cleanpolicy.config import preset
    from cleanpolicy.experiments import setup
    S = setup(preset("quick", dataset="bc", out_dir=str(tmp_path)))
    probe = set(bc.part("val_probe").index)
    train, test = set(bc.part("train").index), set(bc.part("test").index)
    for inst in S.val_pool():
        assert not (set(inst._truth.clean.index) & probe)
    for inst in S.train_pool(0)[:3]:
        assert set(inst._truth.clean.index) <= train
    for _, inst in S.test_pool()[:3]:
        assert set(inst._truth.clean.index) <= test


def test_hypothesis_verdicts_use_each_proposals_comparator():
    from cleanpolicy.experiments import hypothesis_verdicts
    rows = []
    rng = np.random.default_rng(0)
    for split in ["in_distribution", "heldout_severity"]:
        for k in range(20):
            base = {"split": split, "condition": "missing", "severity": 0.1, "inst_seed": k,
                    "preservation": 0.99, "retention": 0.99}
            rows += [{**base, "method": "best_fixed_truth", "repair_score": 0.40 + rng.normal(0, .01)},
                     {**base, "method": "fixed_pipeline", "repair_score": 0.60 + rng.normal(0, .01)},
                     {**base, "method": "dqn", "repair_score": 0.55 + rng.normal(0, .01)}]
    v = hypothesis_verdicts(pd.DataFrame(rows))
    assert v["vs_searched_sequence"]["dqn"]["supported"] is True          # beats the searched sequence
    assert v["h1"]["strongest_conventional_heldout"] == "fixed_pipeline"
    assert v["h1"]["dqn"]["supported"] is False          # loses to the strongest baseline
    assert v["h1"]["dqn"]["diff_mean"] < 0
