# CleanPolicy: Adaptive Sequential Data Cleaning with Reinforcement Learning

**CS 677 Data Quality Assurance, San Diego State University, Fall 2026 (Prof. Hajar Homayouni). Final project code.**
Team: Anusha Anand Karve, Atharva Pravin Hebare, Bhargav Uday Shivbhakta.

Cleaning scripts apply the same operations in the same order to every table. We profile and validate
two public datasets, inject controlled errors with a hidden answer key, compare error detectors, and
test whether a cleaner that checks the table before each step (a Deep Q-Network) repairs more cells
correctly than conventional cleaning, without damaging correct data. Every method is graded on held-out
test tables against the true values.

## What is in this repository

| Item | Where |
|---|---|
| Source code (profiling, validation rules, error injection, detectors, cleaning operations, learned cleaners, baselines, evaluation) | `cleanpolicy/` |
| Results: profiling, rule catalog, detection, test results with 95% bootstrap CIs, before/after quality, subgroups, figures | `results/adult/`, `results/bc/` |
| Trained models (NumPy `.npz` and `.json`) | `results/<dataset>/models/` |
| Example runs of a trained cleaner, saved as text | `sample_runs/` |
| Automated tests (39) | `tests/` |
| Google Colab notebooks used for the full runs | `CleanPolicy_Colab*.ipynb` |
| Scripts that rebuild every number and figure on the poster | `reporting/` |

## Data-quality workflow

1. **Profile** both datasets: completeness, validity, consistency, uniqueness and plausibility (`profile`).
2. **Validate** with explicit rules: numeric ranges, category domains, and the Adult `education`/`education-num` link (`results/<ds>/E1_rule_catalog.csv`).
3. **Corrupt** clean reference tables after splitting them: missing values, noise, spikes, in-range shifts, typos, wrong categories, broken links, exact and near duplicates, at 5/10/20% (15% held out).
4. **Detect** injected numeric errors with range rules, IQR, robust z-score (MAD) and Isolation Forest (`detect`).
5. **Clean** with a hand-written pipeline, a rule-based policy, a greedy policy, a searched fixed sequence, and learned policies (tabular Q-learning, DQN, Double DQN, Dueling DQN).
6. **Evaluate** against the hidden true values: repair score, MAE/RMSE, preservation of correct cells, rows kept, duplicate recall, data quality before and after, downstream classifiers, subgroups, runtime.

## Where each question is answered

| Question | Result file | Finding |
|---|---|---|
| Q1: which native defects does each dataset have? | `E1_native_defects.json`, `E1_dq_dimensions.csv` | Adult: 6,465 cells coded "?" in 3,620 rows; 16,281 labels in a different format (">50K."); 5,982 repeated rows once `fnlwgt` is dropped (uniqueness 0.848). Breast Cancer: none. |
| Q2: how well do rules and statistical detectors find injected errors? | `E2_detection.csv` | Range rules are always precise (precision 1.0) but miss errors that stay in range; statistical detectors trade precision for recall; on near duplicates with noise every detector is weak (F1 0.04 to 0.38). |
| Q3: does the order of cleaning operations matter? | `E6_order_sensitivity.csv`, `E6_order_within_set.csv` | Yes, for some mixtures: with the same operations, order changes repair by up to 0.10 on Adult; by at most 0.02 on Breast Cancer. |
| Q4 (H1): does DQN improve repair by at least 0.05 over the strongest tuned conventional baseline on held-out errors, preserving at least 98% of correct cells? | `H1_verdict.json` (`h1`), `H1_vs_all_methods.csv` | **Significant wins over two fixed baselines; +0.05 target not reached.** DQN vs hand pipeline, Breast Cancer: +0.023 (95% CI [0.008, 0.041]); DQN vs best fixed sequence, Adult: +0.127 ([0.034, 0.222]). Against the strongest method: Adult hand pipeline ahead, -0.025 ([-0.039, -0.013]); Breast Cancer level with rule-based, -0.004 ([-0.013, 0.005]). Preservation stays above 0.98 (0.994 and 0.988). |
| Q5: what defects remain after cleaning, and how do classifiers and subgroups fare? | `E3b_dq_before_after.csv`, `E5_downstream.csv`, `E12_subgroups.csv` | Most cleaners remove nearly all missing cells; residual rule violations differ by method (Adult: 0.099 per row after the searched sequence vs 0.021 after DQN); downstream F1 changes little. |

Recompute the verdicts with `python -m cleanpolicy verdict --dataset adult`.

## Quick start: see a trained agent work (about 2 minutes)

```bash
pip install -r requirements.txt
python -m pytest -q                       # 39 tests
python -m cleanpolicy demo --dataset bc --model results/bc/models/dqn__main__seed0.npz --condition mixed_spike_missing --severity 0.15
```
This loads the trained DQN and cleans one held-out Breast Cancer table, step by step. For each step it
prints what the agent sees, its top three Q-values, the reward and what the action changed. The last
line is the true result, taken from the answer key.
The same output is saved in `sample_runs/bc_dqn_spikes_missing_15pct.txt` (a second run, on near duplicates, is in
`sample_runs/bc_dqn_near_duplicates_15pct.txt`). Breast Cancer ships with scikit-learn, so this needs no download.
Adult is downloaded from UCI on first use (see Install below).

---

# Technical reference

## 1. Install (once)

Tested with **Python 3.13** and the versions pinned in `requirements.txt` (NumPy 2.4, pandas 2.2, scikit-learn 1.6). It also ran unchanged with NumPy 2.5 and pandas 3.0. No GPU and no deep-learning framework needed: DQN is written in NumPy.
Works on Windows, macOS and Linux.

### Option A: Anaconda (recommended if you have it)
Open **Anaconda Prompt** (Windows) or a terminal (macOS/Linux), go to the project folder, then:
```bash
cd path/to/tabular-data-quality-audit
conda env create -f environment.yml     # creates an environment called "cleanpolicy"
conda activate cleanpolicy
```
Every time you come back later, just run `conda activate cleanpolicy` first.
Use this terminal, not Jupyter: the project runs from the command line.

### Option B: plain Python
```bash
cd path/to/tabular-data-quality-audit
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Check that everything works (about 1 minute)

```bash
python -m pytest -q                  # 39 tests: leakage, corruption, actions, masks, DQN maths
python -m cleanpolicy gates          # toy task: every agent must reach 3.00 / 3.00
```

## 3. Run the project

### Quick run: use this first (about 7 min for bc and 17 min for adult on a 2-core laptop)
```bash
python -m cleanpolicy all --dataset bc    --mode quick --jobs 2
python -m cleanpolicy all --dataset adult --mode quick --jobs 2
```
Quick mode uses few episodes and seeds. Its numbers are only a smoke test, so **do not report them.**

### Full run (the results you report)
```bash
python -m cleanpolicy all --dataset bc    --jobs 4
python -m cleanpolicy all --dataset adult --jobs 4
```
* `--jobs N` trains N agents in parallel. Use about the number of CPU cores you have.
* The full run trains 4 algorithms x 5 seeds plus 6 reward ablations x 3 seeds = 38 agents per
  dataset (800 episodes each). Expect several hours per dataset on a laptop; leave it running
  overnight. You can lower the cost with `--episodes 400` or `--seeds 0 1 2`.
* **Adult** is downloaded automatically from UCI the first time. If your network blocks it,
  download `adult.data` and `adult.test` from https://archive.ics.uci.edu/dataset/2/adult
  and put both files in `data/raw/adult/`.
* **Breast Cancer** ships with scikit-learn; nothing to download.


### If a run stops (power cut, sleep, Colab disconnect)
Just run **the same command again**. Progress is saved as it goes:
* each trained agent is saved when it finishes, and agents already trained with the same settings are skipped;
* the sequence search is reused if it finished with the same settings;
* every finished test instance in `evaluate` is saved in `results/<dataset>/eval_checkpoint/` and skipped.
Changing the settings (for example `--episodes`) automatically redoes the affected work.

### Google Colab
Open `CleanPolicy_Colab_BC.ipynb` and `CleanPolicy_Colab_Adult.ipynb` in two Colab tabs (one dataset each, in parallel), or `CleanPolicy_Colab.ipynb` for both in one tab, and run the cells top to bottom. It keeps the project and all
results in your Google Drive (`MyDrive/CleanPolicy`), so a disconnect loses nothing.

### Run one stage at a time
Every stage reads what earlier stages wrote, so you can re-run one without redoing the others:
```bash
python -m cleanpolicy profile  --dataset adult   # E1
python -m cleanpolicy detect   --dataset adult   # E2
python -m cleanpolicy order    --dataset adult   # E6
python -m cleanpolicy search   --dataset adult   # best fixed / condition-specific sequences
python -m cleanpolicy weights  --dataset adult --jobs 4   # choose reward weights on validation data
python -m cleanpolicy train    --dataset adult --jobs 4   # E7, E8, E9
python -m cleanpolicy evaluate --dataset adult   # E3, E4, E5, E10, E12, E15
python -m cleanpolicy plots    --dataset adult   # all charts
```

### Demo for the presentations
Cleans one held-out dataset step by step and shows what the agent sees, its top choices
(Q-values), what each action changed, and the true result from the answer key:
```bash
python -m cleanpolicy demo --dataset adult --model results/adult/models/dqn__main__seed0.npz
python -m cleanpolicy demo --dataset adult --model results/adult/models/dqn__main__seed0.npz --condition mixed_spike_missing --severity 0.2
```
The rewards printed by the demo use the weights in `<out-dir>/<dataset>/reward_weights.json`, so keep
`--out-dir` pointing at the results folder of the trained model (default `results`). A saved sample run is
`python -m cleanpolicy demo --dataset bc --model results/bc/models/dqn__main__seed0.npz --condition mixed_spike_missing --severity 0.15`.

### Transfer to a dataset with real errors (E11, advanced)
Any benchmark given as `dirty.csv` + `clean.csv` (e.g. *Hospital* from the Raha/Baran repository):
```bash
python -m cleanpolicy transfer --dirty path/to/dirty.csv --clean path/to/clean.csv \
       --model results/adult/models/dqn__main__seed0.npz
```

## 4. Where the results go

Everything is written to `results/<dataset>/`:

| File | Contents |
|---|---|
| `E1_profile_raw.csv`, `E1_rule_catalog.csv`, `E1_dq_dimensions.csv`, `E1_native_defects.json` | E1 data profiling, rule catalog, native defects |
| `E2_detection.csv` | E2 error-detector comparison (precision, recall, F1, AUC-PR) |
| `E6_order_sensitivity.csv`, `E6_order_summary.csv` | E6 does cleaning order matter? (the summary is the range over all 24 orderings) |
| `E6_order_within_set.csv` | E6 range among orderings that executed the same operations; written by `reporting/e6_within_set.py` |
| `search_sequences.json` | best fixed / condition-specific sequences chosen on validation |
| `E0_weight_selection.csv`, `reward_weights.json` | reward-weight candidates scored on validation, and the weights chosen |
| `train_logs/*.json`, `models/*` | E7 learning curves, TD loss, Q-values; trained models |
| `E5_test_results.csv` | every method x every held-out test instance (E3, E4, E5, E10), with data quality before and after cleaning |
| `E3b_dq_before_after.csv` | DQ dimensions and residual defects (missing cells, rule violations, duplicate rows) before vs after each method |
| `E10b_severity.csv` | repair score, error reduction, damage and J by error rate (5/10/15/20%) |
| `E5_summary.csv` | means with 95% bootstrap confidence intervals. For the RL methods each (table, seed) run is one row (n = tables x 5 seeds), so these intervals are too narrow; the paired comparisons in this README average seeds per table first |
| `E5_downstream.csv` | logistic regression / random forest accuracy after cleaning |
| `E12_subgroups.csv` | repair quality by sex and race, Adult |
| `E15_headroom.csv`, `E15_headroom_summary.csv` | adaptivity headroom |
| `H1_verdict.json` | hypothesis tests: `h1` (primary hypothesis) and `vs_searched_sequence` (each learned method vs the best fixed sequence found by search); recompute with `python -m cleanpolicy verdict --dataset adult` |
| `H1_vs_all_methods.csv` | DQN against every conventional method on the held-out tables (paired bootstrap); recompute with `python reporting/dqn_vs_all_methods.py` |
| `figures/*.png` | all charts (200 dpi) |
| `manifest.json` | dataset checksums, split sizes, configuration |

## 5. What is in the code

```
cleanpolicy/
  datasets.py      loaders (Adult, Breast Cancer, dirty/clean pairs), fixed 60/20/20 splits
  schema.py        column roles and domain knowledge (ranges, vocabularies, linked fields)
  quality/rules.py rule registry (range, domain, cross-field), used by the environment and evaluator
  quality/profile.py data-quality dimensions and profiling
  corruption.py    corruption lab + hidden answer key
  evaluator.py     the ONLY code that reads the answer key; repair score etc.
  actions.py       the 13 frozen cleaning actions (IDs 0-12) + detectors
  env.py           the MDP: 19-feature observation, masks, reward variants
  agents/dqn.py    DQN / Double DQN / Dueling DQN in NumPy
  agents/tabular.py tabular Q-learning
  baselines.py     no cleaning, random, fixed, rule-based, greedy, sequence search, oracle
  experiments.py   stages E1-E15
  plots.py         charts
  toy.py           toy task for the learning-code gate
tests/             39 tests (+ a generator for an Adult-format test file)
```

### Frozen contracts (do not change without recording it)

**Actions (13):** 0 median impute, 1 KNN impute, 2 mode impute, 3 group-wise impute,
4 clip 3xIQR, 5 clip 1.5xIQR (code columns such as education-num are never clipped; mostly-zero
columns such as capital-gain/loss keep their zeros and get bounds from their non-zero values), 6 Isolation Forest flags set to missing, 7 fix typos,
8 linked-field rule repair, 9 exact dedup, 10 near dedup, 11 drop rule-violating rows, 12 STOP.
Masked when nothing to act on, not applicable, or already used twice.

**Observation (19, all in [0,1], no ground truth):** missing_num, missing_cat, range_viol,
domain_viol, cross_viol, anomaly_rate, iforest_rate, exact_dup, near_dup (these nine are
multiplied by 4 then clipped so small defect rates are visible), rows_kept, cells_changed,
dist_shift, val_utility, last_action, steps_left, used_impute, used_outlier, used_dedup,
numeric_frac.

**Main reward (observable):** `r = w_q*dQ + w_u*dU - w_l*L - w_c*C`

**Weights are chosen on validation data** (`weights` stage, run automatically before `train`):
each candidate in `weight_grid` (config.py) trains one short DQN run (seed 99, not a reported seed),
the greedy policy is scored by mean J on the validation instances, and the best candidate is fixed
for every training run. The test pool is never used. Changing the grid redoes the selection and
retrains the agents.

* `dQ` change in proxy quality (missing, range, domain, cross-field, duplicates), scaled by the starting defect level
* `dU` change in validation macro-F1 of a logistic regression trained on the current data and scored on a
  **trusted clean validation sample** (assumption stated, as in ReClean), scaled by 0.05 and clipped to [-1, 1]
* `L` over-cleaning penalty: changes to cells that **looked clean** (not out of range, not |z|>3,
  not out of vocabulary, not a broken linked pair) + rows dropped for reasons other than
  duplication + distribution shift. Fixing an obviously wrong value is not penalised.
* `C` one per step

**Oracle reward** (`dqn[oracle]`) uses the hidden truth. It is a **privileged diagnostic reference only**,
never the main policy and never part of the fair comparison.

**Masking:** invalid actions are excluded both when acting and in the Bellman target
(`max over valid a'`); unit-tested in `test_masked_bellman_target_ignores_invalid_actions`.

**Primary metric:** repair score = mean of T_num (corrupted numeric cells restored within
0.1 training SD) and A_cat (exact match on corrupted categorical cells); deleted rows count as
not repaired.

**Error reduction (added after the first runs):** the strict 0.1-SD tolerance means an imputed
or clipped value almost never counts as "repaired", so the repair score is small for every
method. `error_reduction` = share of the numeric damage undone on corrupted cells
(errors capped at 3 SD; a missing or deleted value counts as 3 SD). It is reported next to the
repair score, which stays the primary metric.

**Objective J** (used to pick sequences with the answer key, and by the oracle ablation):
`J = mean(error_reduction, A_cat, dup_recall over the components present) - 2*false_mod_rate - lost_rows`.

Also reported: MAE/RMSE (in SD units), false-modification rate, retention, duplicate
precision/recall, steps, runtime, and observable data quality after cleaning (five DQ dimensions
and residual defects: missing cells, rule violations and duplicate rows per row).

**Leakage rules:** exact duplicates removed and splits fixed **before** corruption; the target is
never corrupted, observed, or edited; only `evaluator.py` (and the oracle ablation) reads the
answer key; validation is used for tuning, test only for final results.
Training tables use training rows only and test tables use test rows only. The validation split is cut into two
disjoint halves: `val_probe` (the clean sample behind the reward's validation F1) and `val_tune`
(the tables used to choose reward weights and fixed sequences), so tuning never scores a model on
clean copies of the rows being cleaned. All of this is unit-tested.

## 6. Notes and honest limitations
* Breast Cancer has no real defects; all its errors are synthetic (stated in the manifest).
* Adult rows with native missing values ("?") are profiled in E1, then removed to build the
  clean reference used for controlled corruption. `fnlwgt` is a sampling weight and is not a
  cleaning feature.
* Gaussian noise of 1 SD is largely not recoverable by any action; it is kept on purpose so
  every method is penalised fairly for non-identifiable errors.
* The 19-feature observation summarises the table, so the problem is only partly Markov. The previous
  action enters it as a single scaled index (feature 13), not one-hot.
* The test pool uses two instance seeds (100 and 101), so the unseen error mixture has only 2 test
  tables per dataset. Results at the unseen 15% error rate are reported; for unseen error combinations
  no conclusion is drawn.
* The Dueling head subtracts the mean advantage over all 13 actions, including masked ones (the
  standard formulation); masking is applied afterwards, when acting and in the target.
* `tests/make_adult_fixture.py` writes a **synthetic** file in the Adult format used only for
  tests. Never report numbers from it.
* Not built (outside the scope of this project): a Streamlit app, a PPO/A3C comparison and a
  25-feature observation ablation.

## Poster numbers
The scripts in `reporting/` rebuild every number, table and figure on the poster from a
results folder, and list any number in a LaTeX file that does not appear in the results:
```bash
python reporting/report_numbers.py results numbers.json
python reporting/make_tables.py numbers.json tables.tex
python reporting/report_figures.py results figures
python reporting/e6_within_set.py results
python reporting/crosscheck.py report.tex numbers.json
```
