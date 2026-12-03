from pathlib import Path
from time import perf_counter
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score,
    average_precision_score,
    roc_auc_score
)


# ==========================================
# 1. Project configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

for directory in [
    MODEL_DIR,
    TABLE_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SEED = 42

SEEDS = [7, 21, 42, 84, 100]

TRAIN_FRACTIONS = [
    0.10, 0.25, 0.50, 0.75, 1.00
]

THRESHOLDS = np.unique(
    np.round(
        np.arange(0.05, 1.0, 0.05),
        2
    )
)

HOLDOUT_DAYS = [
    "wednesday",
    "friday"
]

DAY_TRAIN_TARGET = 210000

MIN_RARE_RECORDS = 30

FPR_LIMIT = 0.0025

MIN_SUPPORT = 30

PERM_SAMPLE = 10000

sns.set_theme(style="whitegrid")

print("=" * 65)
print("EXPERIMENT E6: ROBUSTNESS ANALYSIS")
print("=" * 65)


# ==========================================
# 2. Load corrected development datasets
# ==========================================

with open(
    DATA_DIR / "feature_columns.json",
    encoding="utf-8"
) as file:

    all_features = json.load(file)

with open(
    TABLE_DIR / "selected_model_candidates.json",
    encoding="utf-8"
) as file:

    candidates = json.load(file)

train = pd.read_parquet(
    DATA_DIR / "train.parquet"
).reset_index(drop=True)

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet"
).reset_index(drop=True)

y_train = train["Target"].to_numpy()

y_val = validation["Target"].to_numpy()

assert set(y_train) == {0, 1}
assert set(y_val) == {0, 1}

assert not set(all_features) & {
    "Label",
    "Target",
    "Attack_Type",
    "Source_File",
    "Feature_Hash"
}

print(f"\nTraining records: {len(train):,}")
print(f"Validation records: {len(validation):,}")
print(f"Features: {len(all_features)}")
print(f"Candidate roles: {len(candidates)}")


# ==========================================
# 3. Utility functions
# ==========================================

def hash_inputs(data, features):

    X = data[features].astype("float32")

    X = X + np.float32(0.0)

    return pd.util.hash_pandas_object(
        X,
        index=False
    )


train_hashes = hash_inputs(
    train,
    all_features
)

val_hashes = hash_inputs(
    validation,
    all_features
)

assert not val_hashes.isin(
    train_hashes
).any(), "Full-feature overlap detected."

print("\nFull-feature overlap: PASSED")


def subtype_weights(data):

    counts = data[
        "Attack_Type"
    ].value_counts()

    raw = (
        len(data)
        / (len(counts) * counts)
    ) ** 0.5

    clipped = raw.clip(
        lower=0.25,
        upper=10.0
    )

    weights = data[
        "Attack_Type"
    ].map(
        clipped
    ).to_numpy(
        dtype=float
    )

    return weights / weights.mean()


def sample_training(
    data,
    target,
    seed=SEED,
    min_rare=MIN_RARE_RECORDS
):

    if target >= len(data):
        return data.copy()

    fraction = target / len(data)

    samples = []

    for _, group in data.groupby(
        "Attack_Type",
        sort=True
    ):

        n = min(
            len(group),

            max(
                min_rare,
                round(len(group) * fraction)
            )
        )

        samples.append(

            group.sample(
                n=n,
                random_state=seed,
                replace=False
            )
        )

    return pd.concat(
        samples,
        ignore_index=True
    ).sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)


def attack_metrics(
    data,
    predictions,
    metadata
):

    frame = pd.DataFrame({

        "attack_type":
            data["Attack_Type"].to_numpy(),

        "actual":
            data["Target"].to_numpy(),

        "prediction":
            predictions
    })

    rows = []

    for attack, group in frame[
        frame["actual"] == 1
    ].groupby("attack_type"):

        support = len(group)

        detected = int(
            group["prediction"].sum()
        )

        rows.append({

            **metadata,

            "attack_type": attack,

            "support": support,

            "detected": detected,

            "missed": support - detected,

            "recall": detected / support
        })

    return rows


def evaluate(
    model,
    data,
    features,
    threshold=None
):

    X = data[
        features
    ].astype("float32")

    y = data["Target"].to_numpy()

    if set(y) != {0, 1}:

        raise ValueError(
            "Evaluation population must "
            "contain both classes."
        )

    probabilities = model.predict_proba(
        X
    )[:, list(model.classes_).index(1)]

    if threshold is None:

        predictions = model.predict(X)

    else:

        predictions = (
            probabilities >= threshold
        ).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    attacks = attack_metrics(
        data,
        predictions,
        {}
    )

    supported = [
        row["recall"]
        for row in attacks
        if row["support"] >= MIN_SUPPORT
    ]

    bot = [
        row["recall"]
        for row in attacks
        if row["attack_type"] == "Bot"
    ]

    metrics = {

        "accuracy":
            accuracy_score(
                y,
                predictions
            ),

        "precision":
            precision_score(
                y,
                predictions,
                zero_division=0
            ),

        "recall":
            recall_score(
                y,
                predictions,
                zero_division=0
            ),

        "f1_score":
            f1_score(
                y,
                predictions,
                zero_division=0
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y,
                predictions
            ),

        "false_positive_rate":
            fp / (fp + tn),

        "roc_auc":
            roc_auc_score(
                y,
                probabilities
            ),

        "average_precision":
            average_precision_score(
                y,
                probabilities
            ),

        "macro_attack_recall":
            float(np.mean([
                row["recall"]
                for row in attacks
            ])),

        "macro_attack_recall_support30":
            float(np.mean(supported))
            if supported else np.nan,

        "bot_recall":
            bot[0] if bot else np.nan,

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp),

        "evaluation_records":
            len(data)
    }

    return metrics, predictions


def load_candidate(candidate):

    model = joblib.load(
        MODEL_DIR / candidate["model_file"]
    )

    features = candidate["features"]

    if hasattr(model, "feature_names_in_"):

        assert list(
            model.feature_names_in_
        ) == features

    return model


def fit_model(
    estimator,
    data,
    features,
    strategy,
    seed=SEED
):

    model = clone(estimator)

    model.set_params(
        random_state=seed,
        class_weight=None
    )

    sample_weight = None

    if strategy in [
        "Class Balanced",
        "Binary Balanced"
    ]:

        model.set_params(
            class_weight="balanced"
        )

    elif strategy == "Attack Subtype Weighted":

        sample_weight = subtype_weights(
            data
        )

    start = perf_counter()

    model.fit(

        data[features].astype("float32"),

        data["Target"],

        sample_weight=sample_weight
    )

    elapsed = perf_counter() - start

    return model, elapsed


# ==========================================
# 4. E6E: Complete missing subtype experiments
# ==========================================

print("\n" + "=" * 65)
print("E6E: SUBTYPE WEIGHTING + FEATURE SELECTION")
print("=" * 65)

extension_results = []

extension_attacks = []

# Recover the feature subsets using the manifest.
permutation_10 = next(

    c["features"]

    for c in candidates

    if c["subset"] == "Permutation_10"
)

permutation_20 = next(

    c["features"]

    for c in candidates

    if c["subset"] == "Permutation_20"
)

correlation_features = next(

    c["features"]

    for c in candidates

    if c["subset"] == "Correlation"
)

extension_subsets = {

    "Full": all_features,

    "Permutation_10": permutation_10,

    "Permutation_20": permutation_20,

    "Correlation": correlation_features
}

extension_estimators = {

    "Decision Tree": joblib.load(
        MODEL_DIR /
        "decision_tree_tuned.joblib"
    ),

    "Random Forest": joblib.load(
        MODEL_DIR /
        "random_forest_tuned.joblib"
    )
}

extension_manifest = []

for model_name, estimator in (
    extension_estimators.items()
):

    for subset, features in (
        extension_subsets.items()
    ):

        strategy = "Attack Subtype Weighted"

        model, elapsed = fit_model(

            estimator,

            train,

            features,

            strategy
        )

        metrics, predictions = evaluate(

            model,

            validation,

            features
        )

        name = model_name.lower().replace(
            " ", "_"
        )

        filename = (
            f"robust_{name}_subtype_"
            f"{subset.lower()}.joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

        overlap_mask = hash_inputs(
            validation,
            features
        ).isin(
            hash_inputs(train, features)
        )

        metadata = {

            "model": model_name,

            "strategy": strategy,

            "subset": subset,

            "feature_count": len(features),

            "model_file": filename
        }

        extension_results.append({

            **metadata,

            "population": "Full validation",

            **metrics,

            "overlap_rows":
                int(overlap_mask.sum()),

            "training_time_seconds":
                elapsed
        })

        extension_attacks.extend(

            attack_metrics(

                validation,

                predictions,

                {
                    **metadata,

                    "population":
                        "Full validation"
                }
            )
        )

        nonoverlap = validation.loc[
            ~overlap_mask
        ].copy()

        if nonoverlap["Target"].nunique() == 2:

            clean_metrics, clean_predictions = (
                evaluate(
                    model,
                    nonoverlap,
                    features
                )
            )

            extension_results.append({

                **metadata,

                "population":
                    "Subset nonoverlap",

                **clean_metrics,

                "overlap_rows": 0,

                "training_time_seconds":
                    elapsed
            })

            extension_attacks.extend(

                attack_metrics(

                    nonoverlap,

                    clean_predictions,

                    {
                        **metadata,

                        "population":
                            "Subset nonoverlap"
                    }
                )
            )

        extension_manifest.append({

            "candidate_role":
                f"Subtype {model_name} {subset}",

            **metadata,

            "features": features,

            "validation_f1":
                metrics["f1_score"],

            "validation_fpr":
                metrics["false_positive_rate"]
        })

        print(

            f"{model_name} | {subset} | "

            f"F1={metrics['f1_score']:.6f} | "

            f"Bot recall={metrics['bot_recall']:.6f} | "

            f"FPR={metrics['false_positive_rate']:.6f}"
        )


extension_df = pd.DataFrame(
    extension_results
)

extension_df.to_csv(

    TABLE_DIR /
    "subtype_feature_extension_results.csv",

    index=False
)

pd.DataFrame(
    extension_attacks
).to_csv(

    TABLE_DIR /
    "subtype_feature_extension_attacks.csv",

    index=False
)

# Keep the original six shortlisted models.
# Add the best subtype-weighted configuration
# for each algorithm.

for model_name in extension_estimators:

    eligible = [
        c for c in extension_manifest
        if c["model"] == model_name
    ]

    best = max(

        eligible,

        key=lambda c: c["validation_f1"]
    )

    best = dict(best)

    best["candidate_role"] = (
        f"Best Subtype Weighted {model_name}"
    )

    candidates.append(best)


# ==========================================
# 5. E6A: Learning curves
# ==========================================

print("\n" + "=" * 65)
print("E6A: LEARNING CURVES")
print("=" * 65)

learning_rows = []

learning_roles = {

    "Best Overall Decision Tree",

    "Best Overall Random Forest",

    "Best Rare Attack Coverage",

    "Best Subtype Weighted Random Forest"
}

for candidate in candidates:

    role = candidate["candidate_role"]

    if role not in learning_roles:
        continue

    estimator = load_candidate(
        candidate
    )

    features = candidate["features"]

    for fraction in TRAIN_FRACTIONS:

        sampled = sample_training(

            train,

            round(len(train) * fraction),

            seed=SEED
        )

        model, elapsed = fit_model(

            estimator,

            sampled,

            features,

            candidate["strategy"]
        )

        fit_metrics, _ = evaluate(

            model,

            sampled,

            features
        )

        val_metrics, _ = evaluate(

            model,

            validation,

            features
        )

        learning_rows.append({

            "candidate_role": role,

            "model": candidate["model"],

            "strategy": candidate["strategy"],

            "feature_count": len(features),

            "training_fraction": fraction,

            "training_records": len(sampled),

            "training_f1":
                fit_metrics["f1_score"],

            "validation_f1":
                val_metrics["f1_score"],

            "validation_recall":
                val_metrics["recall"],

            "validation_fpr":
                val_metrics["false_positive_rate"],

            "validation_macro_recall":
                val_metrics[
                    "macro_attack_recall_support30"
                ],

            "f1_gap":
                fit_metrics["f1_score"]
                - val_metrics["f1_score"],

            "training_time_seconds":
                elapsed
        })

        print(

            f"{role} | "

            f"Fraction={fraction:.2f} | "

            f"Train F1={fit_metrics['f1_score']:.6f} | "

            f"Val F1={val_metrics['f1_score']:.6f}"
        )


learning_df = pd.DataFrame(
    learning_rows
)

learning_df.to_csv(

    TABLE_DIR / "robustness_learning_curves.csv",

    index=False
)


# ==========================================
# 6. E6B: Random seed sensitivity
# ==========================================

print("\n" + "=" * 65)
print("E6B: RANDOM SEED SENSITIVITY")
print("=" * 65)

seed_rows = []

for candidate in candidates:

    role = candidate["candidate_role"]

    if role not in learning_roles:
        continue

    estimator = load_candidate(
        candidate
    )

    features = candidate["features"]

    for seed in SEEDS:

        model, elapsed = fit_model(

            estimator,

            train,

            features,

            candidate["strategy"],

            seed=seed
        )

        metrics, _ = evaluate(

            model,

            validation,

            features
        )

        seed_rows.append({

            "candidate_role": role,

            "seed": seed,

            **metrics,

            "training_time_seconds":
                elapsed
        })

        print(

            f"{role} | Seed={seed} | "

            f"F1={metrics['f1_score']:.6f} | "

            f"Bot={metrics['bot_recall']:.6f}"
        )


seed_df = pd.DataFrame(seed_rows)

seed_df.to_csv(

    TABLE_DIR / "robustness_seed_results.csv",

    index=False
)

seed_summary = seed_df.groupby(
    "candidate_role"
).agg(

    mean_f1=("f1_score", "mean"),

    std_f1=("f1_score", "std"),

    min_f1=("f1_score", "min"),

    max_f1=("f1_score", "max"),

    mean_recall=("recall", "mean"),

    mean_bot_recall=("bot_recall", "mean"),

    std_bot_recall=("bot_recall", "std"),

    mean_fpr=("false_positive_rate", "mean")
).reset_index()

seed_summary.to_csv(

    TABLE_DIR / "robustness_seed_summary.csv",

    index=False
)

print("\nSEED STABILITY SUMMARY")

print(seed_summary.to_string(index=False))


# ==========================================
# 7. E6C: Classification threshold sensitivity
# ==========================================

print("\n" + "=" * 65)
print("E6C: THRESHOLD SENSITIVITY")
print("=" * 65)

threshold_rows = []

threshold_choices = []

for candidate in candidates:

    role = candidate["candidate_role"]

    features = candidate["features"]

    model = load_candidate(candidate)

    X = validation[
        features
    ].astype("float32")

    probabilities = model.predict_proba(
        X
    )[:, list(model.classes_).index(1)]

    rows = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype("int8")

        tn, fp, fn, tp = confusion_matrix(

            y_val,

            predictions,

            labels=[0, 1]
        ).ravel()

        attack_rows = attack_metrics(

            validation,

            predictions,

            {}
        )

        supported = [

            a["recall"]

            for a in attack_rows

            if a["support"] >= MIN_SUPPORT
        ]

        bot = [

            a["recall"]

            for a in attack_rows

            if a["attack_type"] == "Bot"
        ]

        row = {

            "candidate_role": role,

            "model": candidate["model"],

            "strategy": candidate["strategy"],

            "subset": candidate["subset"],

            "threshold": float(threshold),

            "f1_score":
                f1_score(
                    y_val,
                    predictions,
                    zero_division=0
                ),

            "precision":
                precision_score(
                    y_val,
                    predictions,
                    zero_division=0
                ),

            "recall":
                recall_score(
                    y_val,
                    predictions,
                    zero_division=0
                ),

            "false_positive_rate":
                fp / (fp + tn),

            "macro_attack_recall_support30":
                float(np.mean(supported))
                if supported else np.nan,

            "bot_recall":
                bot[0] if bot else np.nan,

            "TN": int(tn),

            "FP": int(fp),

            "FN": int(fn),

            "TP": int(tp)
        }

        rows.append(row)

    local_df = pd.DataFrame(rows)

    threshold_rows.extend(rows)

    best_f1 = local_df.sort_values(

        ["f1_score", "false_positive_rate"],

        ascending=[False, True]

    ).iloc[0]

    threshold_choices.append({

        **best_f1.to_dict(),

        "objective":
            "Maximum validation F1",

        "model_file":
            candidate["model_file"]
    })

    allowed = local_df[

        local_df["false_positive_rate"]
        <= FPR_LIMIT
    ]

    if not allowed.empty:

        best_recall = allowed.sort_values(

            [

                "macro_attack_recall_support30",

                "f1_score",

                "false_positive_rate"
            ],

            ascending=[False, False, True]

        ).iloc[0]

        threshold_choices.append({

            **best_recall.to_dict(),

            "objective":
                "Maximum macro recall under FPR limit",

            "model_file":
                candidate["model_file"]
        })

    print(

        f"{role} | Best F1 threshold: "

        f"{best_f1['threshold']:.2f}"
    )


threshold_df = pd.DataFrame(
    threshold_rows
)

threshold_df.to_csv(

    TABLE_DIR /
    "robustness_threshold_results.csv",

    index=False
)

threshold_choice_df = pd.DataFrame(
    threshold_choices
)

threshold_choice_df.to_csv(

    TABLE_DIR /
    "robustness_selected_thresholds.csv",

    index=False
)


# ==========================================
# 8. Raw dataset label standardization
# ==========================================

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
    "Web Attack - Sql Injection"
]


def label_key(value):

    return re.sub(

        r"[^a-z0-9]+",

        "",

        str(value).lower()
    )


LABEL_MAP = {

    label_key(label): label

    for label in EXPECTED_LABELS
}

LABEL_MAP["infilteration"] = (
    "Infiltration"
)


def normalize_labels(series):

    keys = series.map(

        lambda x: label_key(x)
        if pd.notna(x) else ""
    )

    for suffix, canonical in [

        ("bruteforce",
         "Web Attack - Brute Force"),

        ("xss",
         "Web Attack - XSS"),

        ("sqlinjection",
         "Web Attack - Sql Injection")
    ]:

        mask = (

            keys.str.startswith("webattack")

            & keys.str.endswith(suffix)
        )

        keys.loc[mask] = label_key(
            canonical
        )

    labels = keys.map(LABEL_MAP)

    invalid = (

        labels.isna()

        & series.notna()

        & series.astype("string")
        .str.strip().ne("")
    )

    if invalid.any():

        raise ValueError(

            f"Unknown labels: "

            f"{series[invalid].unique().tolist()}"
        )

    return labels


# ==========================================
# 9. Raw CSV loading
# ==========================================

print("\n" + "=" * 65)
print("E6D: RAW SOURCE-DAY HOLDOUT")
print("=" * 65)

raw_files = sorted(
    RAW_DIR.rglob("*.csv")
)

assert len(raw_files) == 8, (
    "Expected eight CIC-IDS2017 CSV files."
)

IDENTIFIERS = {

    "flowid",

    "sourceip",

    "srcip",

    "destinationip",

    "dstip",

    "timestamp"
}

raw_parts = []

raw_features = None

raw_cleaning_log = []

for path in raw_files:

    print(f"Loading {path.name}")

    frame = pd.read_csv(

        path,

        encoding="latin-1",

        low_memory=False
    )

    frame.columns = (
        frame.columns.str.strip()
    )

    initial_rows = len(frame)

    assert not frame.columns.duplicated().any()

    if "Label" not in frame.columns:

        raise ValueError(
            f"Missing Label: {path.name}"
        )

    frame["Attack_Type"] = normalize_labels(

        frame["Label"]
    )

    frame = frame.dropna(
        subset=["Attack_Type"]
    ).copy()

    feature_names = [

        c for c in frame.columns

        if c not in [
            "Label",
            "Attack_Type"
        ]

        and label_key(c) not in IDENTIFIERS
    ]

    if raw_features is None:

        raw_features = feature_names.copy()

    elif set(feature_names) != set(raw_features):

        raise ValueError(
            f"Incompatible schema: {path.name}"
        )

    # Deliberately reconstruct features from raw
    # data rather than reuse the global feature list.

    X = frame[raw_features].apply(

        pd.to_numeric,

        errors="coerce"

    ).astype("float32")

    X = X.replace(

        [np.inf, -np.inf],

        np.nan
    )

    valid = X.notna().all(axis=1)

    X = X.loc[valid].copy()

    X = X + np.float32(0.0)

    labels = frame.loc[
        valid,
        "Attack_Type"
    ]

    X["Attack_Type"] = (
        labels.to_numpy()
    )

    X["Target"] = (

        X["Attack_Type"] != "BENIGN"

    ).astype("int8")

    match = re.search(

        r"Monday|Tuesday|Wednesday|Thursday|Friday",

        path.name,

        flags=re.IGNORECASE
    )

    if match is None:

        raise ValueError(
            f"Cannot identify day: {path.name}"
        )

    X["Capture_Day"] = (

        match.group().lower()
    )

    X["Source_File"] = path.name

    raw_cleaning_log.append({

        "file": path.name,

        "original_rows": initial_rows,

        "valid_rows": len(X),

        "removed_rows":
            initial_rows - len(X)
    })

    raw_parts.append(X)

    del frame, X, labels


pd.DataFrame(
    raw_cleaning_log
).to_csv(

    TABLE_DIR /
    "robustness_raw_cleaning_log.csv",

    index=False
)


# ==========================================
# 10. Training-only duplicate resolution
# ==========================================

def clean_day_training(data):

    data = data.copy()

    hashes = hash_inputs(

        data,

        raw_features
    )

    data["_hash"] = hashes

    conflicts = data.groupby(

        "_hash"

    )["Attack_Type"].nunique()

    conflicts = conflicts[

        conflicts > 1

    ].index

    conflict_mask = data[
        "_hash"
    ].isin(conflicts)

    conflict_rows = int(
        conflict_mask.sum()
    )

    data = data.loc[

        ~conflict_mask

    ].copy()

    before = len(data)

    data = data.drop_duplicates(

        subset=["_hash"]

    ).reset_index(drop=True)

    duplicate_rows = before - len(data)

    data = data.drop(columns="_hash")

    return (

        data,

        conflict_rows,

        duplicate_rows
    )


# ==========================================
# 11. Fresh model settings
# ==========================================

# Fixed settings for exploratory day-holdout.
# No loading of models tuned on the full week.

day_estimators = {

    "Decision Tree":

        DecisionTreeClassifier(

            max_depth=20,

            min_samples_leaf=5,

            random_state=SEED
        ),

    "Random Forest":

        RandomForestClassifier(

            n_estimators=50,

            max_depth=20,

            min_samples_leaf=5,

            max_features="sqrt",

            random_state=SEED,

            n_jobs=-1
        )
}

day_strategies = [

    "Unweighted",

    "Class Balanced",

    "Attack Subtype Weighted"
]

day_results = []

day_attack_results = []

day_ranking_results = []

day_split_log = []


# ==========================================
# 12. Construct independent day partitions
# ==========================================

for holdout_day in HOLDOUT_DAYS:

    print("\n" + "=" * 65)

    print(
        f"HOLDOUT DAY: {holdout_day.upper()}"
    )

    print("=" * 65)

    development = pd.concat(

        [

            part for part in raw_parts

            if part["Capture_Day"].iloc[0]
            != holdout_day
        ],

        ignore_index=True
    )

    holdout = pd.concat(

        [

            part for part in raw_parts

            if part["Capture_Day"].iloc[0]
            == holdout_day
        ],

        ignore_index=True
    )

    original_development_rows = len(
        development
    )

    development, conflicts, duplicates = (
        clean_day_training(development)
    )

    cleaned_training_rows = len(
        development
    )

    development = sample_training(

        development,

        DAY_TRAIN_TARGET,

        seed=SEED
    )

    # Remove constant features using only
    # the current development partition.

    features = [

        feature for feature in raw_features

        if development[feature].nunique() > 1
    ]

    print(

        f"Training records: "

        f"{len(development):,}"
    )

    print(

        f"Holdout records: "

        f"{len(holdout):,}"
    )

    print(

        f"Available features: "

        f"{len(features)}"
    )

    train_attacks = set(

        development.loc[

            development["Target"] == 1,

            "Attack_Type"
        ]
    )

    holdout_attacks = set(

        holdout.loc[

            holdout["Target"] == 1,

            "Attack_Type"
        ]
    )

    unseen = holdout_attacks - train_attacks

    print(
        "Unseen attack categories:",
        sorted(unseen)
    )

    day_split_log.append({

        "holdout_day": holdout_day,

        "original_development_rows":
            original_development_rows,

        "training_conflicts_removed":
            conflicts,

        "training_duplicates_removed":
            duplicates,

        "cleaned_development_rows":
            cleaned_training_rows,

        "sampled_training_rows":
            len(development),

        "holdout_rows":
            len(holdout),

        "feature_count":
            len(features),

        "unseen_attack_categories":
            "; ".join(sorted(unseen))
    })


    # ======================================
    # 13. Train-only feature ranking
    # ======================================

    rank_train, rank_eval = train_test_split(

        development,

        test_size=0.25,

        random_state=SEED,

        stratify=development["Target"]
    )

    # Limit permutation importance costs.

    rank_eval = sample_training(

        rank_eval,

        PERM_SAMPLE,

        seed=SEED
    )

    ranking_model = RandomForestClassifier(

        n_estimators=50,

        max_depth=20,

        min_samples_leaf=5,

        random_state=SEED,

        n_jobs=-1
    )

    ranking_model.fit(

        rank_train[features].astype("float32"),

        rank_train["Target"]
    )

    perm = permutation_importance(

        ranking_model,

        rank_eval[features].astype("float32"),

        rank_eval["Target"],

        scoring="f1",

        n_repeats=3,

        random_state=SEED,

        n_jobs=1
    )

    ranking = pd.DataFrame({

        "feature": features,

        "permutation_importance":
            perm.importances_mean,

        "importance_std":
            perm.importances_std
    }).sort_values(

        "permutation_importance",

        ascending=False
    )

    ranking["holdout_day"] = holdout_day

    day_ranking_results.extend(

        ranking.to_dict("records")
    )

    top10 = ranking.head(10)[
        "feature"
    ].tolist()

    print("\nNew training-only top 10 features:")

    print(top10)

    day_subsets = {

        "Full": features,

        "Permutation_10": top10
    }


    # ======================================
    # 14. Day-specific overlap checks
    # ======================================

    nonoverlap_masks = {}

    common_mask = pd.Series(

        True,

        index=holdout.index
    )

    for subset, selected in (
        day_subsets.items()
    ):

        overlap = hash_inputs(

            holdout,

            selected

        ).isin(

            hash_inputs(

                development,

                selected
            )
        )

        nonoverlap_masks[subset] = (
            ~overlap
        )

        common_mask &= ~overlap

        print(

            f"{subset}: "

            f"{int(overlap.sum()):,} "

            "overlapping holdout records"
        )

    print(

        f"Common nonoverlap holdout records: "

        f"{int(common_mask.sum()):,}"
    )


    # ======================================
    # 15. Train fresh classifiers
    # ======================================

    for model_name, estimator in (
        day_estimators.items()
    ):

        for strategy in day_strategies:

            for subset, selected in (
                day_subsets.items()
            ):

                model, elapsed = fit_model(

                    estimator,

                    development,

                    selected,

                    strategy
                )

                populations = {

                    "Full holdout":
                        holdout,

                    "Subset nonoverlap":

                        holdout.loc[
                            nonoverlap_masks[subset]
                        ],

                    "Common nonoverlap":

                        holdout.loc[
                            common_mask
                        ]
                }

                for population, evaluation_data in (
                    populations.items()
                ):

                    if evaluation_data[
                        "Target"
                    ].nunique() != 2:

                        print(

                            f"Skipping {population}: "

                            "insufficient classes."
                        )

                        continue

                    metrics, predictions = (
                        evaluate(

                            model,

                            evaluation_data,

                            selected
                        )
                    )

                    metadata = {

                        "holdout_day":
                            holdout_day,

                        "model":
                            model_name,

                        "strategy":
                            strategy,

                        "subset":
                            subset,

                        "population":
                            population,

                        "feature_count":
                            len(selected)
                    }

                    attacks = attack_metrics(

                        evaluation_data,

                        predictions,

                        metadata
                    )

                    for row in attacks:

                        row["unseen_attack"] = (

                            row["attack_type"]
                            in unseen
                        )

                    day_attack_results.extend(
                        attacks
                    )

                    unseen_rows = [

                        a for a in attacks

                        if a["unseen_attack"]
                    ]

                    unseen_support = sum(

                        a["support"]

                        for a in unseen_rows
                    )

                    unseen_detected = sum(

                        a["detected"]

                        for a in unseen_rows
                    )

                    unseen_recall = (

                        unseen_detected
                        / unseen_support

                        if unseen_support

                        else np.nan
                    )

                    day_results.append({

                        **metadata,

                        **metrics,

                        "training_records":
                            len(development),

                        "training_time_seconds":
                            elapsed,

                        "unseen_attack_support":
                            unseen_support,

                        "unseen_attack_recall":
                            unseen_recall,

                        "overlap_rows":

                            int(
                                (
                                    ~nonoverlap_masks[
                                        subset
                                    ]
                                ).sum()
                            )

                            if population
                            == "Full holdout"

                            else 0
                    })

                    if population == "Full holdout":

                        print(

                            f"{model_name} | "

                            f"{strategy} | {subset} | "

                            f"F1={metrics['f1_score']:.6f} | "

                            f"Recall={metrics['recall']:.6f} | "

                            f"Unseen recall={unseen_recall:.6f}"
                        )

                del model

    # Save incrementally after every day.

    pd.DataFrame(
        day_results
    ).to_csv(

        TABLE_DIR /
        "robustness_day_holdout_results.csv",

        index=False
    )

    pd.DataFrame(
        day_attack_results
    ).to_csv(

        TABLE_DIR /
        "robustness_day_attack_results.csv",

        index=False
    )

    pd.DataFrame(
        day_ranking_results
    ).to_csv(

        TABLE_DIR /
        "robustness_day_feature_rankings.csv",

        index=False
    )

    pd.DataFrame(
        day_split_log
    ).to_csv(

        TABLE_DIR /
        "robustness_day_split_log.csv",

        index=False
    )

    del development, holdout

    del rank_train, rank_eval, ranking_model

    del populations, evaluation_data


del raw_parts


# ==========================================
# 16. Generate learning curves
# ==========================================

for role, group in learning_df.groupby(

    "candidate_role"
):

    group = group.sort_values(
        "training_records"
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(

        group["training_records"],

        group["training_f1"] * 100,

        marker="o",

        label="Training F1"
    )

    ax.plot(

        group["training_records"],

        group["validation_f1"] * 100,

        marker="s",

        label="Validation F1"
    )

    ax.set_xlabel(
        "Training observations"
    )

    ax.set_ylabel(
        "F1-score (%)"
    )

    ax.set_title(
        f"Learning Curve: {role}"
    )

    ax.legend()

    fig.tight_layout()

    safe = role.lower().replace(
        " ", "_"
    )

    fig.savefig(

        FIGURE_DIR /
        f"e6_learning_{safe}.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 17. Seed stability plots
# ==========================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)

sns.boxplot(

    data=seed_df,

    x="candidate_role",

    y="f1_score",

    ax=ax
)

sns.stripplot(

    data=seed_df,

    x="candidate_role",

    y="f1_score",

    color="black",

    ax=ax
)

ax.set_title(
    "Model Stability Across Five Random Seeds"
)

ax.set_xlabel("")

ax.set_ylabel("Validation F1-score")

plt.xticks(rotation=25, ha="right")

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /
    "e6_random_seed_stability.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 18. Threshold sensitivity plots
# ==========================================

for role, group in threshold_df.groupby(

    "candidate_role"
):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(

        group["threshold"],

        group["f1_score"] * 100,

        marker="o",

        label="F1-score"
    )

    ax.plot(

        group["threshold"],

        group["recall"] * 100,

        label="Overall recall"
    )

    ax.plot(

        group["threshold"],

        group["bot_recall"] * 100,

        label="Bot recall"
    )

    ax.set_xlabel(
        "Classification threshold"
    )

    ax.set_ylabel(
        "Performance (%)"
    )

    ax2 = ax.twinx()

    ax2.plot(

        group["threshold"],

        group["false_positive_rate"] * 100,

        color="indianred",

        linestyle="--",

        label="False positive rate"
    )

    ax2.set_ylabel(
        "False positive rate (%)"
    )

    handles1, labels1 = (
        ax.get_legend_handles_labels()
    )

    handles2, labels2 = (
        ax2.get_legend_handles_labels()
    )

    ax.legend(

        handles1 + handles2,

        labels1 + labels2,

        loc="best"
    )

    ax.set_title(
        f"Threshold Sensitivity: {role}"
    )

    fig.tight_layout()

    safe = role.lower().replace(
        " ", "_"
    )

    fig.savefig(

        FIGURE_DIR /
        f"e6_threshold_{safe}.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 19. Source-day performance plots
# ==========================================

day_df = pd.DataFrame(
    day_results
)

day_attack_df = pd.DataFrame(
    day_attack_results
)

for day in HOLDOUT_DAYS:

    plot_data = day_df[

        (day_df["holdout_day"] == day)

        & (
            day_df["population"]
            == "Full holdout"
        )
    ].copy()

    plot_data["configuration"] = (

        plot_data["model"]

        + " | "

        + plot_data["subset"]
    )

    for metric in [

        "f1_score",

        "recall",

        "false_positive_rate",

        "unseen_attack_recall"
    ]:

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        sns.barplot(

            data=plot_data,

            x="configuration",

            y=metric,

            hue="strategy",

            errorbar=None,

            ax=ax
        )

        ax.set_title(

            f"{day.title()} Holdout: "

            f"{metric.replace('_', ' ').title()}"
        )

        ax.set_xlabel("")

        ax.set_ylabel(
            metric.replace("_", " ").title()
        )

        plt.xticks(
            rotation=20,
            ha="right"
        )

        fig.tight_layout()

        fig.savefig(

            FIGURE_DIR /

            f"e6_{day}_{metric}.png",

            dpi=300,

            bbox_inches="tight"
        )

        plt.close(fig)


    # Attack-specific heatmap.

    heat_data = day_attack_df[

        (day_attack_df["holdout_day"] == day)

        & (
            day_attack_df["population"]
            == "Full holdout"
        )
    ].copy()

    heat_data["configuration"] = (

        heat_data["model"]

        + " | "

        + heat_data["strategy"]

        + " | "

        + heat_data["subset"]
    )

    matrix = heat_data.pivot(

        index="attack_type",

        columns="configuration",

        values="recall"
    )

    fig, ax = plt.subplots(
        figsize=(17, 7)
    )

    sns.heatmap(

        matrix * 100,

        annot=True,

        fmt=".1f",

        cmap="RdYlGn",

        vmin=0,

        vmax=100,

        ax=ax
    )

    ax.set_title(

        f"{day.title()} Holdout: "

        "Attack-Specific Recall"
    )

    ax.set_xlabel("")

    plt.xticks(
        rotation=65,
        ha="right"
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /
        f"e6_{day}_attack_heatmap.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 20. Save expanded candidate manifest
# ==========================================

with open(

    TABLE_DIR /
    "robustness_candidate_manifest.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidates,

        file,

        indent=4
    )

config = {

    "seeds": SEEDS,

    "training_fractions":
        TRAIN_FRACTIONS,

    "thresholds":
        THRESHOLDS.tolist(),

    "holdout_days":
        HOLDOUT_DAYS,

    "day_training_target":
        DAY_TRAIN_TARGET,

    "minimum_rare_records":
        MIN_RARE_RECORDS,

    "fpr_limit":
        FPR_LIMIT,

    "day_feature_ranking":
        "Training-only permutation importance",

    "day_test_evaluated":
        True,

    "reserved_random_test_evaluated":
        False
}

with open(

    TABLE_DIR /
    "robustness_experiment_configuration.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        config,

        file,

        indent=4
    )


# ==========================================
# 21. Final summary
# ==========================================

print("\n" + "=" * 65)

print("SUBTYPE FEATURE EXTENSION SUMMARY")

print("=" * 65)

print(

    extension_df[

        extension_df["population"]
        == "Full validation"

    ][[

        "model",

        "subset",

        "feature_count",

        "f1_score",

        "macro_attack_recall_support30",

        "bot_recall",

        "false_positive_rate"

    ]].to_string(index=False)
)

print("\nRAW SOURCE-DAY HOLDOUT SUMMARY")

print(

    day_df[

        day_df["population"]
        == "Full holdout"

    ][[

        "holdout_day",

        "model",

        "strategy",

        "subset",

        "accuracy",

        "f1_score",

        "recall",

        "unseen_attack_recall",

        "false_positive_rate"

    ]].to_string(index=False)
)

print("\nSELECTED OPERATING THRESHOLDS")

print(

    threshold_choice_df[[

        "candidate_role",

        "objective",

        "threshold",

        "f1_score",

        "recall",

        "false_positive_rate"

    ]].to_string(index=False)
)

print("\n" + "=" * 65)

print("ROBUSTNESS ANALYSIS COMPLETED")

print("=" * 65)

print(
    f"Learning curve configurations: "
    f"{len(learning_df)}"
)

print(
    f"Seed experiments: "
    f"{len(seed_df)}"
)

print(
    f"Threshold evaluations: "
    f"{len(threshold_df)}"
)

print(
    f"Source-day model configurations: "
    f"{len(day_df[day_df['population'] == 'Full holdout'])}"
)

print(
    f"Final candidate roles: "
    f"{len(candidates)}"
)

print(
    "\nReserved random test parquet "
    "was not loaded."
)

print(
    "Raw day experiments may reuse original "
    "records from that random test partition."
)

print("\nResults saved to:", TABLE_DIR)

print("Figures saved to:", FIGURE_DIR)
