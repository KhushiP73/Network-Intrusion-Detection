# Fixes applied to this version (2026-12-03)

This version starts from the uploaded `Network-Intrusion-Detection-main`
project and fixes the flaws found in the 2026-12-03 review. **No earlier
results were changed** — the original tables and figures are untouched.
Everything new is listed below.

## 1. The major flaw: Destination Port in the headline models (FIXED, measured)

The best models (M1–M8) and the day-holdout results kept Destination Port
as a feature. The port alone separates benign from malicious traffic
(single-feature audit: accuracy 0.873, recall 0.791, ROC-AUC 0.908), so
the day-holdout numbers were port-assisted. The only no-port test shipped
before was on the random split, where the port barely matters.

**Fix:** new script `src/11_no_port_day_holdout.py` (Experiment E7) repeats
the day-holdout experiment of script 09 with exactly the same design —
same raw files, same cleaning, same 210,000-record stratified training
sample, same fresh (untuned) model settings, same holdout days — with one
change only: Destination Port removed (70 → 69 features). It also adds
1%-FPR thresholds fitted on validation only and a calibration check.

**Result — the port is not the whole story.** Random-split scores barely
move (DT F1 0.9957 → 0.9937, RF 0.9945 → 0.9935), and the day-holdout
numbers do **not** collapse the way a pure shortcut would:

| Holdout, default threshold 0.5 | With port (orig.) | Without port (E7) |
| --- | --- | --- |
| Wednesday DT recall / F1 | 0.011 / 0.022 | 0.016 / 0.032 |
| Wednesday RF recall / F1 | 0.005 / 0.009 | 0.005 / 0.010 |
| Wednesday RF ROC-AUC | 0.964 | 0.946 |
| Friday DT recall / F1 | 0.283 / 0.441 | 0.207 / 0.339 |
| Friday RF recall / F1 | 0.282 / 0.440 | 0.281 / 0.438 |
| Friday RF ROC-AUC | — | 0.839 |

The honest headline is the ranking result, not the 0.5-threshold recall:
at the 1%-FPR threshold fitted on validation only, Random Forest catches
**68.8% of Wednesday attacks (F1 0.810)** without the port. The forest's
ranking survives the shift; its default threshold does not. The tree does
not rank at all (Wednesday ROC-AUC 0.565, near chance).

Per-attack, the transfer is narrow: Friday recall comes almost entirely
from DDoS (RF 0.63); Bot and PortScan are 0.0. On Wednesday only
slowloris is detected at all (RF 0.18). Volumetric attacks transfer;
stealthy ones do not.

Side effect of removing the port, documented not hidden: rows that differ
only by port become identical, so Wednesday development cleaning removes
76,538 conflicting-label rows (vs 6,790 in the global clean) and 410,213
duplicates. See `results/tables/no_port_fix_audit.json`.

New files: `results/tables/no_port_day_holdout_results.csv`,
`no_port_random_test_results.csv`, `no_port_per_attack_results.csv`,
`no_port_thresholds.csv`, `no_port_calibration.csv`,
`no_port_fix_audit.json`, `results/models/decision_tree_no_port.joblib`,
`results/models/random_forest_no_port.joblib`.

## 2. No hypothesis (FIXED)

No hypothesis existed anywhere in the code. Three numbered hypotheses
(H1 random split, H2 unseen days, H3 the port shortcut) are now stated in
`README.md` with the verdict for each after E7.

## 3. Feature-selection headline numbers overlap training data (FIXED)

The `Full validation` rows in `feature_selection_results.csv` overlap the
training data by up to 241,400 rows. New file
`results/tables/feature_selection_clean_nonoverlap.csv` contains only the
`Common nonoverlap` population (44 rows) — quote from that file, not from
the full-validation rows.

## 4. Empty README, no reproducibility docs (FIXED)

`README.md` was 0 bytes. It now documents the hypothesis, the data
(including the download route), cleaning counts, splits, how to run every
script, a results map, and the limitations that must appear in the report.

## 5. No calibration (FIXED, small)

New file `results/tables/no_port_calibration.csv`: on the random test set
Brier ≈ 0.0017, log loss 0.008–0.027, ECE 0.001–0.002 (Platt/isotonic,
fitted on validation only, improve log loss and ECE). On the holdout days
Brier is 0.29–0.34 and the tree's log loss reaches 11.4 — calibration
cannot fix the distribution shift. The report should say so in one line.

## What is still NOT fixed (say so in the report, do not hide it)

- The headline M1–M8 models still keep Destination Port. E7 is a
  separate experiment, not a replacement of the headline models. The
  report must present both and name the port as a limitation.
- The Friday 1%-FPR threshold does not transfer: fitted for FPR ≤ 0.01 on
  validation, it gives FPR 0.042 on the Friday holdout (Random Forest).
  The benign distribution shifts too.
- Rare classes still have tiny test support (Heartbleed n=2, Sql
  Injection n=3, Infiltration n=5). Quote them with confidence intervals
  only.

## Verification

Script 03 was re-run from the raw data on this machine and reproduced the
original preprocessing tables byte-identically (same cleaning counts,
same split sizes: train 210,044, validation 374,482, test 374,482, 70
features). E7 ran on the same processed splits. Seed 42 throughout.
