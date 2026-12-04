# Network Intrusion Detection Using Machine Learning

A comparison of Decision Tree and Random Forest classifiers on the real
CIC-IDS2017 dataset. Course project for Introduction to Machine Learning
(Group of 5). Deadline: Friday 4 December 2026.

## Hypothesis

**H1 — Random split.** On a random stratified split, Decision Tree and
Random Forest will perform almost identically (F1 within 0.005), because
CIC-IDS2017 attack traffic is highly separable and both models can fit the
same decision boundaries.

**H2 — Unseen days.** On a day holdout (train on some days, test on a
completely unseen day), Random Forest will beat Decision Tree, because
ensemble averaging reduces variance and the forest's probability ranking
survives distribution shift better than a single tree's hard splits.

**H3 — The port shortcut.** Removing Destination Port will barely change
random-split scores but will collapse day-holdout recall, because the port
is a shortcut: it identifies the attack from the service, not from the
traffic behaviour. (Tested in Experiment E7, script 11.)

## Results at a glance

| Test | Decision Tree | Random Forest |
| --- | --- | --- |
| Random test, F1 | 0.9961 (M1, 47 features) | 0.9961 (M1-class model) |
| Friday holdout, F1 (with port) | 0.542 | 0.542 |
| Wednesday holdout, recall (with port) | 0.011 | 0.005 |
| Friday holdout, F1 (no port, E7) | 0.339 | 0.438 |
| Wednesday holdout, recall (no port, E7) | 0.016 | 0.005 |
| Wednesday holdout, RF recall at 1% FPR threshold (no port, E7) | 0.139 | **0.688** |
| Wednesday holdout, ROC-AUC (no port, E7) | 0.565 | 0.946 |

H1 holds (DT 0.9957 vs RF 0.9945 on the frozen test set). H2 holds only
for ranking, not for recall at the default threshold: on the Wednesday
holdout the forest's ROC-AUC is 0.946 against the tree's 0.565, but both
models' recall at threshold 0.5 is near zero — until the threshold is
moved to the 1% FPR point fitted on validation, where the forest catches
68.8% of Wednesday attacks. H3 is half wrong in an interesting way:
removing the port barely changes random-split scores (DT F1 0.9957 →
0.9937) and does not collapse the day holdout either — Friday RF recall
is 0.281 with or without the port. The port costs the tree on Friday
(recall 0.283 → 0.207) but the forest's ranking never depended on it.
See `FIXES.md` for the full before/after table.

## Data

CIC-IDS2017, the dataset named in the project proposal. Eight CSV files,
one per day-part, 2,830,743 rows, 79 columns, downloaded from the
Hugging Face mirror `bencorn/CICIDS2017` (file `csvs/MachineLearningCSV.zip`)
because the official UNB download is form-gated. The files are identical
to the official release (row counts and class distribution verified
against the UNB documentation).

The dataset is **not** included in this repository (1.1 GB). Download it
with:

```bash
mkdir -p data/raw
# download csvs/MachineLearningCSV.zip from
# https://huggingface.co/datasets/bencorn/CICIDS2017
# unzip it and place the 8 MachineLearningCSV/*.csv files in data/raw/
```

Cleaning (script 03): 2,827,876 valid rows after removing rows with
missing/infinite feature values. 6,790 conflicting-label rows removed
(identical feature vectors with different labels, mostly DoS Hulk vs
BENIGN — see `results/tables/conflicting_label_records.csv`). 324,542
exact duplicate feature rows removed. 8 constant features removed.
Final feature count: 70.

Splits (seed 42, stratified by attack type, 70/15/15): training pool
1,747,580 rows, sampled down to **210,044** training records (rare
classes kept at a minimum of 30 records); validation 374,482; test
374,482. Feature-hash audit confirms zero overlap between train,
validation and test.

Note: only 959,008 of the 2,496,544 cleaned rows are used (210k train +
374k validation + 374k test). The training pool was capped at 210,000
records for compute reasons; the rest of the pool was not used.

## How to run

Python 3.11+ with the packages in `requirements.txt`
(`pip install -r requirements.txt`). Scripts run in order from the
project root:

| Script | What it does |
| --- | --- |
| `src/01_inspect_data.py` | Raw dataset inspection and class distribution |
| `src/02_eda.py` | Exploratory analysis and figures |
| `src/03_preprocess.py` | Cleaning, splits, `data/processed/*.parquet` |
| `src/04_train_baseline.py` | Baseline Decision Tree / Random Forest |
| `src/05_leakage_audit.py` | Leakage audit, incl. no-port random-split ablation |
| `src/05_generalization_audit.py` | Random vs day holdout (with port) |
| `src/06_class_imbalance.py` | Class-weight / undersampling / subtype-weight strategies |
| `src/07_feature_selection.py` | MDI / mutual-information / permutation subsets |
| `src/08_attack_analysis.py` | Per-attack recall with confidence intervals |
| `src/09_robustness_analysis.py` | Seeds, thresholds, day holdouts, frozen candidates |
| `src/10_final_evaluation.py` | Frozen final evaluation on the test set |
| `src/11_no_port_day_holdout.py` | **Fix (E7): day holdout without Destination Port + calibration** |

Expected runtime for the full pipeline: several hours (Random Forest
hyperparameter search alone takes ~8 minutes; the day-holdout section
evaluates on full 700k-row days). Script 11 alone takes ~20 minutes.

## Results map

All results are in `results/` — ~110 tables and ~28 figures.

- **Main results:** `results/tables/final_evaluation_results.csv`,
  `final_report_M1_default.csv` (classification report for the best
  model), `results/tables/final_attack_results.csv` (per-attack recall
  with confidence intervals).
- **Generalisation:** `results/tables/robustness_day_holdout_results.csv`
  (with port) and `results/tables/no_port_day_holdout_results.csv`
  (without port, E7).
- **Feature selection:** use
  `results/tables/feature_selection_clean_nonoverlap.csv` — the
  `Common nonoverlap` population only. The `Full validation` rows in
  `feature_selection_results.csv` overlap the training data (up to
  241,400 rows) and must not be quoted.
- **Thresholds:** `results/tables/robustness_selected_thresholds.csv`
  (with port) and `results/tables/no_port_thresholds.csv` (without
  port). All thresholds were fitted on validation only, never on the
  test set or the holdout days.
- **Calibration:** `results/tables/no_port_calibration.csv` (Brier,
  log loss, ECE; Platt and isotonic fitted on validation only).
- **Figures:** `results/figures/` (confusion matrices, ROC curves,
  per-attack recall, threshold curves, day-holdout comparisons).

## Limitations (must appear in the report)

1. **Destination Port is a shortcut.** The best model keeps it, and the
   headline random-split scores are port-assisted. E7 measures the
   generalisation cost of removing it.
2. **Day and attack family are confounded.** Every attack family appears
   on exactly one day; only BENIGN spans days. A day holdout is
   therefore a zero-shot unseen-family test by construction, and low
   holdout recall is expected, not a bug.
3. **Rare classes have tiny test support** (Heartbleed n=2, Sql
   Injection n=3, Infiltration n=5 in the test set). Their recall
   values are reported with confidence intervals and flagged
   `limited_support`; do not quote them as point estimates.
4. **No calibration was run before E7**, and the baseline Decision Tree
   fits the training data perfectly (train accuracy 1.0) — it is
   overfit; the tuned tree is the reported model.

## Fixes applied to this version (2026-12-03)

See `FIXES.md`. In short: script 11 (no-port day holdout + thresholds +
calibration), a clean non-overlap feature-selection table, this README,
and a hypothesis. No earlier results were changed; the original tables
are untouched.

## Reproducibility

Seed 42 throughout. `results/tables/preprocessing_audit.json` records
the split sizes and cleaning counts; `results/tables/final_evaluation_audit.json`
records the frozen evaluation (no training at final evaluation, no
threshold tuning on the test set, test SHA-256 recorded).
`results/tables/no_port_fix_audit.json` records the E7 run.
