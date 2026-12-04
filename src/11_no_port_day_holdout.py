"""
11_no_port_day_holdout.py

FIX SCRIPT (added 2026-12-03) -- Experiment E7: no-port day holdout.

Problem fixed
-------------
The headline models in this project (M1-M8, and the day-holdout results in
09_robustness_analysis.py) keep "Destination Port" as a feature. Destination
Port alone separates benign from malicious traffic (single-feature audit in
05_generalization_audit.py: accuracy 0.873, recall 0.791, ROC-AUC 0.908),
so the day-holdout numbers (Friday F1 0.54, Wednesday recall 0.011) are
port-assisted and do not measure true generalisation to unseen attack
families. The only no-port ablation shipped before this script was on the
random split, where the port barely matters.

This script repeats the day-holdout experiment of 09_robustness_analysis.py
with exactly the same design -- same raw files, same cleaning, same
210,000-record stratified training sample, same fresh (untuned) model
settings, same holdout days -- with one change only: "Destination Port" is
removed from the feature set (70 -> 69 features). It also adds:

  * the same no-port models evaluated on the frozen random test set,
  * recall at the 1% false-positive-rate threshold fitted on validation
    only (never on the holdout days or the test set),
  * a small calibration check (Platt / isotonic, fitted on validation
    only): Brier score, log loss and ECE on the test set and both
    holdout days.

Run order: 01 -> 03 (regenerates data/processed) -> 11.

Outputs (results/tables/):
  no_port_day_holdout_results.csv   -- Wednesday / Friday, full + non-overlap
  no_port_random_test_results.csv   -- frozen random test set, no port
  no_port_per_attack_results.csv    -- per-attack recall, all populations
  no_port_thresholds.csv            -- 1% FPR thresholds from validation
  no_port_calibration.csv           -- Brier / NLL / ECE, test + holdouts
  no_port_fix_audit.json            -- run audit (seed, features, sizes)

Models (results/models/):
  decision_tree_no_port.joblib, random_forest_no_port.joblib  -- trained on the 210k train split
"""

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "results" / "tables"
MODEL_DIR = ROOT / "results" / "models"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PORT_FEATURE = "Destination Port"
HOLDOUT_DAYS = ["wednesday", "friday"]
DAY_TRAIN_TARGET = 210000
MIN_RARE_RECORDS = 30
FPR_LIMIT = 0.01

# Fresh (untuned) settings, identical to the day-holdout settings in
# 09_robustness_analysis.py, so the only difference is the port.
DAY_ESTIMATORS = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20, min_samples_leaf=5, random_state=SEED
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=50,
        max_depth=20,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=SEED,
        n_jobs=-1,
    ),
}


def log(message):
    print(message, flush=True)


# ----------------------------------------------------------------------
# 1. Label standardisation (copied from 09_robustness_analysis.py)
# ----------------------------------------------------------------------
EXPECTED_LABELS = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack - Brute Force",
    "Web Attack - XSS",
    "Web Attack - Sql Injection",
]


def label_key(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


LABEL_MAP = {label_key(label): label for label in EXPECTED_LABELS}
LABEL_MAP["infilteration"] = "Infiltration"


def normalize_labels(series):
    keys = series.map(lambda x: label_key(x) if pd.notna(x) else "")
    for suffix, canonical in [
        ("bruteforce", "Web Attack - Brute Force"),
        ("xss", "Web Attack - XSS"),
        ("sqlinjection", "Web Attack - Sql Injection"),
    ]:
        mask = keys.str.startswith("webattack") & keys.str.endswith(suffix)
        keys.loc[mask] = label_key(canonical)
    labels = keys.map(LABEL_MAP)
    invalid = (
        labels.isna() & series.notna() & series.astype("string").str.strip().ne("")
    )
    if invalid.any():
        raise ValueError(f"Unknown labels: {series[invalid].unique().tolist()}")
    return labels


# ----------------------------------------------------------------------
# 2. Raw loading + cleaning (copied from 09_robustness_analysis.py)
# ----------------------------------------------------------------------
IDENTIFIERS = {"flowid", "sourceip", "srcip", "destinationip", "dstip", "timestamp"}


def hash_inputs(data, features):
    X = data[features].astype("float32")
    X = X + np.float32(0.0)
    return pd.util.hash_pandas_object(X, index=False)


def load_raw_parts():
    raw_files = sorted(RAW_DIR.rglob("*.csv"))
    assert len(raw_files) == 8, "Expected eight CIC-IDS2017 CSV files."
    raw_parts = []
    raw_features = None
    for path in raw_files:
        log(f"Loading {path.name}")
        frame = pd.read_csv(path, encoding="latin-1", low_memory=False)
        frame.columns = frame.columns.str.strip()
        frame["Attack_Type"] = normalize_labels(frame["Label"])
        frame = frame.dropna(subset=["Attack_Type"]).copy()
        feature_names = [
            c
            for c in frame.columns
            if c not in ["Label", "Attack_Type"]
            and label_key(c) not in IDENTIFIERS
        ]
        if raw_features is None:
            raw_features = feature_names.copy()
        elif set(feature_names) != set(raw_features):
            raise ValueError(f"Incompatible schema: {path.name}")
        X = frame[raw_features].apply(pd.to_numeric, errors="coerce").astype("float32")
        X = X.replace([np.inf, -np.inf], np.nan)
        valid = X.notna().all(axis=1)
        X = X.loc[valid].copy()
        X = X + np.float32(0.0)
        labels = frame.loc[valid, "Attack_Type"]
        X["Attack_Type"] = labels.to_numpy()
        X["Target"] = (X["Attack_Type"] != "BENIGN").astype("int8")
        match = re.search(
            r"Monday|Tuesday|Wednesday|Thursday|Friday",
            path.name,
            flags=re.IGNORECASE,
        )
        X["Capture_Day"] = match.group().lower()
        X["Source_File"] = path.name
        raw_parts.append(X)
        del frame, X, labels
    return raw_parts, raw_features


def clean_day_training(data, features):
    """Remove conflicting-label rows, then exact duplicates (by feature hash)."""
    data = data.copy()
    data["_hash"] = hash_inputs(data, features)
    conflicts = data.groupby("_hash")["Attack_Type"].nunique()
    conflicts = conflicts[conflicts > 1].index
    conflict_mask = data["_hash"].isin(conflicts)
    conflict_rows = int(conflict_mask.sum())
    data = data.loc[~conflict_mask].copy()
    before = len(data)
    data = data.drop_duplicates(subset=["_hash"]).reset_index(drop=True)
    duplicate_rows = before - len(data)
    return data.drop(columns="_hash"), conflict_rows, duplicate_rows


def sample_training(data, target, seed=SEED, min_rare=MIN_RARE_RECORDS):
    if target >= len(data):
        return data.copy()
    fraction = target / len(data)
    samples = []
    for _, group in data.groupby("Attack_Type", sort=True):
        n = min(
            len(group),
            max(min_rare, round(len(group) * fraction)),
        )
        samples.append(group.sample(n=n, random_state=seed, replace=False))
    return pd.concat(samples, ignore_index=True).sample(
        frac=1, random_state=seed
    ).reset_index(drop=True)


# ----------------------------------------------------------------------
# 3. Metrics
# ----------------------------------------------------------------------
def binary_metrics(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2
        if (tp + fn) > 0 and (tn + fp) > 0
        else 0.0,
        "roc_auc": roc_auc_score(y_true, y_proba),
        "average_precision": average_precision_score(y_true, y_proba),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def per_attack_rows(data, y_pred, metadata):
    rows = []
    for attack_type in sorted(data["Attack_Type"].unique()):
        mask = (data["Attack_Type"] == attack_type).to_numpy()
        detected = int(((y_pred == 1) & mask).sum())
        support = int(mask.sum())
        rows.append(
            {
                **metadata,
                "attack_type": attack_type,
                "support": support,
                "detected": detected,
                "missed": support - detected,
                "recall": detected / support if support else 0.0,
            }
        )
    return rows


def ece_score(y_true, y_proba, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_proba, bins[1:-1])
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        total += abs(y_proba[mask].mean() - y_true[mask].mean()) * mask.mean()
    return float(total)


def calibration_metrics(y_true, y_proba):
    return {
        "brier": float(brier_score_loss(y_true, y_proba)),
        "log_loss": float(
            log_loss(y_true, np.clip(y_proba, 1e-15, 1 - 1e-15))
        ),
        "ece": ece_score(y_true, y_proba),
    }


# ----------------------------------------------------------------------
# 4. Load processed splits + feature list
# ----------------------------------------------------------------------
log("=" * 65)
log("EXPERIMENT E7: NO-PORT DAY HOLDOUT (FIX SCRIPT)")
log("=" * 65)

with open(DATA_DIR / "feature_columns.json", encoding="utf-8") as file:
    all_features = json.load(file)

assert PORT_FEATURE in all_features, "Destination Port not in feature list"
features = [f for f in all_features if f != PORT_FEATURE]
log(f"Features: {len(all_features)} -> {len(features)} (removed {PORT_FEATURE})")

train = pd.read_parquet(DATA_DIR / "train.parquet").reset_index(drop=True)
validation = pd.read_parquet(DATA_DIR / "validation.parquet").reset_index(drop=True)
test = pd.read_parquet(DATA_DIR / "test.parquet").reset_index(drop=True)
log(f"Train: {len(train):,} | Validation: {len(validation):,} | Test: {len(test):,}")

# ----------------------------------------------------------------------
# 5. Train no-port models on the frozen 210k train split
# ----------------------------------------------------------------------
X_train = train[features].to_numpy(dtype="float32")
y_train = train["Target"].to_numpy()
X_val = validation[features].to_numpy(dtype="float32")
y_val = validation["Target"].to_numpy()
X_test = test[features].to_numpy(dtype="float32")
y_test = test["Target"].to_numpy()

models = {}
val_proba = {}
for name, estimator in DAY_ESTIMATORS.items():
    t0 = time.time()
    estimator.fit(X_train, y_train)
    log(f"Trained {name} (no port) in {time.time() - t0:.1f}s")
    models[name] = estimator
    val_proba[name] = estimator.predict_proba(X_val)[:, 1]
    joblib.dump(estimator, MODEL_DIR / f"{name.lower().replace(' ', '_')}_no_port.joblib")

# ----------------------------------------------------------------------
# 6. Thresholds at 1% FPR, fitted on validation only
# ----------------------------------------------------------------------
threshold_rows = []
thresholds = {}
for name in models:
    proba = val_proba[name]
    candidates = np.unique(np.round(np.arange(0.01, 1.0, 0.01), 2))
    best_t, best_recall = 0.5, -1.0
    for t in candidates:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if fpr <= FPR_LIMIT and rec > best_recall:
            best_t, best_recall = t, rec
    thresholds[name] = best_t
    threshold_rows.append(
        {
            "model": name,
            "features": "no Destination Port",
            "fpr_limit": FPR_LIMIT,
            "threshold": best_t,
            "validation_recall_at_threshold": best_recall,
            "validation_fpr_at_threshold": float(
                ((val_proba[name] >= best_t) & (y_val == 0)).sum()
                / max((y_val == 0).sum(), 1)
            ),
        }
    )
    log(f"{name}: 1% FPR threshold = {best_t:.2f} (val recall {best_recall:.4f})")

pd.DataFrame(threshold_rows).to_csv(TABLE_DIR / "no_port_thresholds.csv", index=False)

# ----------------------------------------------------------------------
# 7. Random test set, no port
# ----------------------------------------------------------------------
random_rows = []
per_attack = []
calibration_rows = []
for name, model in models.items():
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = binary_metrics(y_test, pred, proba)
    random_rows.append(
        {
            "model": name,
            "features": "no Destination Port",
            "population": "Full test",
            "evaluation_records": len(test),
            **metrics,
        }
    )
    # recall at the validation 1% FPR threshold
    pred_t = (proba >= thresholds[name]).astype(int)
    metrics_t = binary_metrics(y_test, pred_t, proba)
    random_rows.append(
        {
            "model": name,
            "features": "no Destination Port",
            "population": "Full test @ 1% FPR threshold",
            "evaluation_records": len(test),
            "threshold": thresholds[name],
            **metrics_t,
        }
    )
    per_attack.extend(
        per_attack_rows(
            test,
            pred,
            {
                "model": name,
                "features": "no Destination Port",
                "population": "Full test",
                "operating_point": "Default 0.5",
            },
        )
    )
    for method, p in [("uncalibrated", proba)]:
        cm = calibration_metrics(y_test, p)
        calibration_rows.append(
            {"model": name, "features": "no Destination Port",
             "population": "Full test", "method": method, **cm}
        )

pd.DataFrame(random_rows).to_csv(
    TABLE_DIR / "no_port_random_test_results.csv", index=False
)

# ----------------------------------------------------------------------
# 8. Calibration models, fitted on validation only
# ----------------------------------------------------------------------
calibrators = {}
for name, model in models.items():
    # FrozenEstimator keeps the already-fitted model fixed; only the
    # calibrator is fitted, on validation data.
    platt = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    platt.fit(X_val, y_val)
    calibrators[(name, "Platt")] = platt
    isotonic = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
    isotonic.fit(X_val, y_val)
    calibrators[(name, "Isotonic")] = isotonic
    for method, cal in [("Platt", platt), ("Isotonic", isotonic)]:
        p = cal.predict_proba(X_test)[:, 1]
        cm = calibration_metrics(y_test, p)
        calibration_rows.append(
            {"model": name, "features": "no Destination Port",
             "population": "Full test", "method": method, **cm}
        )

# ----------------------------------------------------------------------
# 9. Day holdouts, no port (same design as 09, port removed)
# ----------------------------------------------------------------------
raw_parts, raw_features = load_raw_parts()
raw_features_no_port = [f for f in raw_features if f != PORT_FEATURE]
log(f"Raw features: {len(raw_features)} -> {len(raw_features_no_port)}")

day_rows = []
for holdout_day in HOLDOUT_DAYS:
    log("\n" + "=" * 65)
    log(f"HOLDOUT DAY (NO PORT): {holdout_day.upper()}")
    log("=" * 65)
    development = pd.concat(
        [part for part in raw_parts if part["Capture_Day"].iloc[0] != holdout_day],
        ignore_index=True,
    )
    holdout = pd.concat(
        [part for part in raw_parts if part["Capture_Day"].iloc[0] == holdout_day],
        ignore_index=True,
    )
    development, conflicts, duplicates = clean_day_training(
        development, raw_features_no_port
    )
    log(f"Development cleaned: {len(development):,} "
        f"(conflicts removed {conflicts:,}, duplicates {duplicates:,})")
    dev_sample = sample_training(development, DAY_TRAIN_TARGET)
    log(f"Development sample: {len(dev_sample):,}")
    X_dev = dev_sample[raw_features_no_port].to_numpy(dtype="float32")
    y_dev = dev_sample["Target"].to_numpy()

    # Overlap: identical feature vectors (no-port features) on both sides.
    holdout_hashes = hash_inputs(holdout, raw_features_no_port)
    dev_hashes = hash_inputs(dev_sample, raw_features_no_port)
    overlap_mask = holdout_hashes.isin(set(dev_hashes)).to_numpy()
    nonoverlap = holdout.loc[~overlap_mask].reset_index(drop=True)
    log(f"Holdout: {len(holdout):,} rows, overlap {int(overlap_mask.sum()):,}, "
        f"non-overlap {len(nonoverlap):,}")

    for name, template in DAY_ESTIMATORS.items():
        t0 = time.time()
        model = template.__class__(**template.get_params())
        model.fit(X_dev, y_dev)
        log(f"Trained {name} on {holdout_day} development in {time.time() - t0:.1f}s")
        for population, frame in [("Full holdout", holdout), ("Subset nonoverlap", nonoverlap)]:
            X_h = frame[raw_features_no_port].to_numpy(dtype="float32")
            y_h = frame["Target"].to_numpy()
            proba = model.predict_proba(X_h)[:, 1]
            pred = (proba >= 0.5).astype(int)
            metrics = binary_metrics(y_h, pred, proba)
            day_rows.append(
                {
                    "model": name,
                    "features": "no Destination Port",
                    "holdout_day": holdout_day,
                    "population": population,
                    "evaluation_records": len(frame),
                    "overlap_rows": int(overlap_mask.sum())
                    if population == "Full holdout"
                    else 0,
                    "training_records": len(dev_sample),
                    **metrics,
                }
            )
            pred_t = (proba >= thresholds[name]).astype(int)
            metrics_t = binary_metrics(y_h, pred_t, proba)
            day_rows.append(
                {
                    "model": name,
                    "features": "no Destination Port",
                    "holdout_day": holdout_day,
                    "population": population + " @ 1% FPR threshold",
                    "evaluation_records": len(frame),
                    "overlap_rows": int(overlap_mask.sum())
                    if population == "Full holdout"
                    else 0,
                    "training_records": len(dev_sample),
                    "threshold": thresholds[name],
                    **metrics_t,
                }
            )
            per_attack.extend(
                per_attack_rows(
                    frame.reset_index(drop=True),
                    pred,
                    {
                        "model": name,
                        "features": "no Destination Port",
                        "holdout_day": holdout_day,
                        "population": population,
                        "operating_point": "Default 0.5",
                    },
                )
            )
            # Calibration on the holdout day: the Platt/isotonic calibrators
            # were fitted on the frozen-train models, not on these fresh
            # day-holdout models, so only uncalibrated scores are reported
            # here. Calibrated day-holdout scores would need calibrators
            # fitted per day-holdout model.
            cm = calibration_metrics(y_h, proba)
            calibration_rows.append(
                {"model": name, "features": "no Destination Port",
                 "population": f"{holdout_day} holdout ({population})",
                 "method": "uncalibrated", **cm}
            )

pd.DataFrame(day_rows).to_csv(
    TABLE_DIR / "no_port_day_holdout_results.csv", index=False
)
pd.DataFrame(per_attack).to_csv(
    TABLE_DIR / "no_port_per_attack_results.csv", index=False
)
pd.DataFrame(calibration_rows).to_csv(
    TABLE_DIR / "no_port_calibration.csv", index=False
)

audit = {
    "script": "11_no_port_day_holdout.py",
    "seed": SEED,
    "features_removed": [PORT_FEATURE],
    "feature_count": len(features),
    "train_records": len(train),
    "validation_records": len(validation),
    "test_records": len(test),
    "holdout_days": HOLDOUT_DAYS,
    "day_train_target": DAY_TRAIN_TARGET,
    "fpr_limit": FPR_LIMIT,
    "thresholds_1pct_fpr": thresholds,
    "day_estimators": {
        name: {k: str(v) for k, v in est.get_params().items()}
        for name, est in DAY_ESTIMATORS.items()
    },
    "notes": [
        "Same design as 09_robustness_analysis.py day holdout; only change is removing Destination Port.",
        "Thresholds fitted on validation only. Calibration fitted on validation only.",
        "Non-overlap populations exclude holdout rows whose no-port feature vector also appears in the development sample.",
    ],
}
with open(TABLE_DIR / "no_port_fix_audit.json", "w", encoding="utf-8") as file:
    json.dump(audit, file, indent=2)

log("\nE7 COMPLETE")
log(f"Tables: {TABLE_DIR}")
log(f"Models: {MODEL_DIR}")
