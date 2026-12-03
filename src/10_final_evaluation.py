from pathlib import Path
from time import perf_counter
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn

from scipy.stats import binomtest

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MIN_SUPPORT = 30
FPR_LIMIT = 0.0025
TIMING_REPEATS = 3

sns.set_theme(style="whitegrid")

print("=" * 70)
print("EXPERIMENT E7: FINAL HELD-OUT EVALUATION")
print("=" * 70)


# ==========================================
# 2. LOAD DEVELOPMENT CONFIGURATIONS
# ==========================================

with open(
    DATA_DIR / "feature_columns.json",
    encoding="utf-8"
) as file:
    all_features = json.load(file)

with open(
    TABLE_DIR / "robustness_candidate_manifest.json",
    encoding="utf-8"
) as file:
    candidates = json.load(file)

thresholds = pd.read_csv(
    TABLE_DIR / "robustness_selected_thresholds.csv"
)

assert len(candidates) == 8

assert len({
    c["candidate_role"]
    for c in candidates
}) == 8

assert not thresholds.duplicated(
    ["candidate_role", "objective"]
).any()

FORBIDDEN = {
    "target",
    "label",
    "attacktype",
    "sourcefile",
    "featurehash",
    "flowid",
    "sourceip",
    "destinationip",
    "srcip",
    "dstip",
    "timestamp",
    "captureday"
}


def normalized_name(value):
    return "".join(
        c for c in value.lower()
        if c.isalnum()
    )


assert not any(
    normalized_name(f) in FORBIDDEN
    for f in all_features
)


# ==========================================
# 3. DEFINE FROZEN EVALUATION PLAN
# ==========================================

evaluation_plan = []

for number, candidate in enumerate(
    candidates, start=1
):

    model_id = f"M{number}"

    features = candidate["features"]

    assert len(features) == len(set(features))
    assert set(features).issubset(all_features)

    configurations = [
        {
            "operating_point": "Default",
            "threshold": None
        }
    ]

    selected = thresholds[
        thresholds["candidate_role"]
        == candidate["candidate_role"]
    ]

    expected_objectives = {
        "Maximum validation F1",
        "Maximum macro recall under FPR limit"
    }

    assert set(selected["objective"]) == (
        expected_objectives
    )

    for row in selected.itertuples():

        assert row.model_file == (
            candidate["model_file"]
        )

        if row.objective == "Maximum validation F1":

            operating_point = "F1 Optimized"

        else:

            operating_point = "Recall Optimized"

            assert row.false_positive_rate <= (
                FPR_LIMIT + 1e-12
            )

        threshold = float(row.threshold)

        assert 0 <= threshold <= 1

        configurations.append({
            "operating_point": operating_point,
            "threshold": threshold
        })

    for config in configurations:

        evaluation_plan.append({
            **candidate,
            "model_id": model_id,
            **config
        })


# Include original baseline models.

baseline_models = [

    (
        "B1",
        "Dummy Classifier",
        "dummy_classifier_baseline.joblib"
    ),

    (
        "B2",
        "Decision Tree",
        "decision_tree_baseline.joblib"
    ),

    (
        "B3",
        "Random Forest",
        "random_forest_baseline.joblib"
    )
]

for model_id, name, filename in baseline_models:

    evaluation_plan.append({

        "model_id": model_id,

        "candidate_role": f"Baseline {name}",

        "model": name,

        "strategy": "Baseline",

        "subset": "Full",

        "feature_count": len(all_features),

        "features": all_features,

        "model_file": filename,

        "operating_point": "Default",

        "threshold": None
    })

assert len(evaluation_plan) == 27


# ==========================================
# 4. FREEZE MODEL FILES AND CONFIGURATIONS
# ==========================================

def file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


model_checksums = {}

for config in evaluation_plan:

    filename = config["model_file"]

    path = MODEL_DIR / filename

    if not path.exists():

        raise FileNotFoundError(
            f"Missing trained model: {filename}"
        )

    if filename not in model_checksums:

        model_checksums[filename] = (
            file_sha256(path)
        )


frozen_plan = {

    "evaluation_plan": evaluation_plan,

    "model_checksums_sha256": model_checksums,

    "random_seed": SEED,

    "validation_fpr_limit": FPR_LIMIT,

    "minimum_attack_support": MIN_SUPPORT,

    "python_version": platform.python_version(),

    "sklearn_version": sklearn.__version__,

    "pandas_version": pd.__version__,

    "numpy_version": np.__version__
}

freeze_path = (
    TABLE_DIR / "final_frozen_evaluation_plan.json"
)

# Refuse to silently overwrite a previously frozen
# plan with modified models or thresholds.

if freeze_path.exists():

    with open(
        freeze_path,
        encoding="utf-8"
    ) as file:

        previous_plan = json.load(file)

    if previous_plan != frozen_plan:

        raise RuntimeError(
            "Frozen evaluation plan has changed. "
            "Do not modify models or thresholds "
            "after inspecting test results."
        )

else:

    with open(
        freeze_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            frozen_plan,
            file,
            indent=4
        )

print("\nFrozen evaluation plan: PASSED")

print(
    f"Model files: {len(model_checksums)}"
)

print(
    f"Evaluation configurations: "
    f"{len(evaluation_plan)}"
)


# ==========================================
# 5. LOAD RESERVED TEST DATASET
# ==========================================

train = pd.read_parquet(
    DATA_DIR / "train.parquet"
).reset_index(drop=True)

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet"
).reset_index(drop=True)

test = pd.read_parquet(
    DATA_DIR / "test.parquet"
).reset_index(drop=True)

y_test = test["Target"].to_numpy()

for name, data in [

    ("Training", train),

    ("Validation", validation),

    ("Test", test)
]:

    assert set(data["Target"].unique()) == {0, 1}

    assert np.isfinite(
        data[all_features].to_numpy()
    ).all()

    assert (
        data["Target"]
        == (data["Attack_Type"] != "BENIGN")
    ).all()

    print(
        f"{name} records: {len(data):,}"
    )

print("\nTest binary distribution:")

print(
    test["Target"].value_counts()
)

print("\nTest attack distribution:")

print(
    test["Attack_Type"].value_counts()
)

test_distribution = (

    test["Attack_Type"]

    .value_counts()

    .rename_axis("attack_type")

    .reset_index(name="support")
)

test_distribution.to_csv(

    TABLE_DIR / "final_test_distribution.csv",

    index=False
)


# ==========================================
# 6. FLOAT32 PARTITION OVERLAP AUDIT
# ==========================================

def hash_inputs(data, features):

    X = data[features].astype("float32")

    X = X + np.float32(0.0)

    return pd.util.hash_pandas_object(

        X,

        index=False
    )


train_hash = hash_inputs(
    train, all_features
)

validation_hash = hash_inputs(
    validation, all_features
)

test_hash = hash_inputs(
    test, all_features
)

partition_audit = {

    "train_validation_overlap": int(

        validation_hash.isin(train_hash).sum()
    ),

    "train_test_overlap": int(

        test_hash.isin(train_hash).sum()
    ),

    "validation_test_overlap": int(

        test_hash.isin(validation_hash).sum()
    )
}

print("\nFull-feature partition overlap:")

print(partition_audit)

assert not any(
    partition_audit.values()
), "Full-feature partition overlap detected."

print("\nFull-feature integrity audit: PASSED")


# ==========================================
# 7. AUDIT REDUCED FEATURE REPRESENTATIONS
# ==========================================

overlap_rows = []

nonoverlap_masks = {}

common_mask = np.ones(
    len(test),
    dtype=bool
)

unique_subsets = {}

for config in evaluation_plan:

    unique_subsets[
        config["subset"]
    ] = config["features"]


for subset, features in unique_subsets.items():

    train_hash = hash_inputs(
        train, features
    )

    validation_hash = hash_inputs(
        validation, features
    )

    test_hash = hash_inputs(
        test, features
    )

    train_overlap = test_hash.isin(
        train_hash
    ).to_numpy()

    validation_overlap = test_hash.isin(
        validation_hash
    ).to_numpy()

    development_overlap = (

        train_overlap | validation_overlap
    )

    mask = ~development_overlap

    nonoverlap_masks[subset] = mask

    common_mask &= mask

    overlap_rows.append({

        "subset": subset,

        "feature_count": len(features),

        "test_records": len(test),

        "train_overlap": int(
            train_overlap.sum()
        ),

        "validation_overlap": int(
            validation_overlap.sum()
        ),

        "development_overlap": int(
            development_overlap.sum()
        ),

        "overlap_percent": float(
            development_overlap.mean() * 100
        ),

        "nonoverlap_records": int(
            mask.sum()
        )
    })

overlap_df = pd.DataFrame(overlap_rows)

overlap_df["common_records"] = int(
    common_mask.sum()
)

overlap_df.to_csv(

    TABLE_DIR / "final_test_overlap_audit.csv",

    index=False
)

print("\nREDUCED FEATURE OVERLAP AUDIT")

print(
    overlap_df.to_string(index=False)
)

print(
    f"\nCommon nonoverlap test population: "
    f"{common_mask.sum():,} / {len(test):,}"
)

common_support = pd.DataFrame({

    "full_count":

        test["Attack_Type"].value_counts(),

    "common_count":

        test.loc[
            common_mask,
            "Attack_Type"
        ].value_counts()
}).fillna(0).astype(int)

common_support["retention_percent"] = (

    common_support["common_count"]

    / common_support["full_count"]

    * 100
)

common_support.to_csv(

    TABLE_DIR / "final_test_common_support.csv"
)


# ==========================================
# 8. WILSON CONFIDENCE INTERVALS
# ==========================================

def wilson_interval(successes, total):

    if total == 0:
        return np.nan, np.nan

    z = 1.959963984540054

    p = successes / total

    denominator = 1 + z**2 / total

    center = (

        p + z**2 / (2 * total)

    ) / denominator

    margin = (

        z * np.sqrt(

            p * (1 - p) / total

            + z**2 / (4 * total**2)
        )

    ) / denominator

    return (

        max(0.0, center - margin),

        min(1.0, center + margin)
    )


# ==========================================
# 9. ATTACK-SPECIFIC EVALUATION
# ==========================================

def attack_metrics(data, predictions, metadata):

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

        lower, upper = wilson_interval(

            detected,

            support
        )

        rows.append({

            **metadata,

            "attack_type": attack,

            "support": support,

            "detected": detected,

            "missed": support - detected,

            "recall": detected / support,

            "ci_lower": lower,

            "ci_upper": upper,

            "limited_support":
                support < MIN_SUPPORT
        })

    return rows


# ==========================================
# 10. OVERALL EVALUATION METRICS
# ==========================================

def evaluate(
    data,
    predictions,
    probabilities,
    metadata
):

    y = data["Target"].to_numpy()

    assert len(y) == len(predictions)

    assert set(y) == {0, 1}

    tn, fp, fn, tp = confusion_matrix(

        y,

        predictions,

        labels=[0, 1]

    ).ravel()

    attacks = attack_metrics(

        data,

        predictions,

        metadata
    )

    supported = [

        row["recall"]

        for row in attacks

        if row["support"] >= MIN_SUPPORT
    ]

    bot_recall = next(

        (
            row["recall"]

            for row in attacks

            if row["attack_type"] == "Bot"
        ),

        np.nan
    )

    fpr = fp / (fp + tn)

    recall_lower, recall_upper = wilson_interval(

        tp,

        tp + fn
    )

    fpr_lower, fpr_upper = wilson_interval(

        fp,

        fp + tn
    )

    result = {

        **metadata,

        "evaluation_records": len(data),

        "accuracy": accuracy_score(
            y, predictions
        ),

        "precision": precision_score(
            y,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y,
            predictions,
            zero_division=0
        ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y, predictions
            ),

        "mcc": matthews_corrcoef(
            y, predictions
        ),

        "specificity": tn / (tn + fp),

        "false_positive_rate": fpr,

        "false_negative_rate": fn / (fn + tp),

        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "average_precision":
            average_precision_score(
                y, probabilities
            ),

        "macro_attack_recall": float(
            np.mean([
                a["recall"] for a in attacks
            ])
        ),

        "macro_attack_recall_support30": (

            float(np.mean(supported))

            if supported else np.nan
        ),

        "bot_recall": bot_recall,

        "recall_ci_lower": recall_lower,

        "recall_ci_upper": recall_upper,

        "fpr_ci_lower": fpr_lower,

        "fpr_ci_upper": fpr_upper,

        "within_validation_fpr_limit":
            bool(fpr <= FPR_LIMIT),

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp)
    }

    return result, attacks


# ==========================================
# 11. GROUP CONFIGURATIONS BY SAVED MODEL
# ==========================================

grouped_plan = {}

for config in evaluation_plan:

    grouped_plan.setdefault(

        config["model_file"],

        []
    ).append(config)

results = []

attack_results = []

timing_results = []

prediction_store = {}

probability_store = {}

error_records = []


# ==========================================
# 12. FINAL TEST EVALUATION
# ==========================================

for filename, configs in grouped_plan.items():

    first = configs[0]

    model_id = first["model_id"]

    role = first["candidate_role"]

    features = first["features"]

    model_path = MODEL_DIR / filename

    assert file_sha256(model_path) == (
        model_checksums[filename]
    )

    model = joblib.load(model_path)

    assert model.n_features_in_ == len(features)

    if hasattr(model, "feature_names_in_"):

        assert list(
            model.feature_names_in_
        ) == features

    print("\n" + "=" * 70)

    print(f"{model_id}: {role}")

    print("=" * 70)

    X_test = test[features].astype("float32")

    X_validation = validation[
        features
    ].astype("float32")

    positive_index = list(
        model.classes_
    ).index(1)

    # Verify the frozen model against its
    # previously recorded validation performance.

    validation_default = model.predict(
        X_validation
    )

    validation_probabilities = model.predict_proba(

        X_validation

    )[:, positive_index]

    if "validation_f1" in first:

        reproduced_f1 = f1_score(

            validation["Target"],

            validation_default
        )

        assert np.isclose(

            reproduced_f1,

            first["validation_f1"],

            atol=1e-7,

            rtol=0
        ), f"Validation mismatch: {filename}"


    # Warm-up before measuring batch inference.

    model.predict_proba(
        X_test.iloc[:100]
    )

    prediction_times = []

    probability_times = []

    for _ in range(TIMING_REPEATS):

        start = perf_counter()

        default_predictions = model.predict(
            X_test
        )

        prediction_times.append(
            perf_counter() - start
        )

        start = perf_counter()

        probabilities = model.predict_proba(

            X_test

        )[:, positive_index]

        probability_times.append(
            perf_counter() - start
        )

    median_prediction_time = float(
        np.median(prediction_times)
    )

    median_probability_time = float(
        np.median(probability_times)
    )

    model_size = (
        model_path.stat().st_size
        / (1024 ** 2)
    )

    if hasattr(model, "tree_"):

        total_nodes = model.tree_.node_count
        tree_count = 1
        mean_depth = model.get_depth()

    elif hasattr(model, "estimators_"):

        total_nodes = sum(
            tree.tree_.node_count
            for tree in model.estimators_
        )

        tree_count = len(model.estimators_)

        mean_depth = float(
            np.mean([
                tree.get_depth()
                for tree in model.estimators_
            ])
        )

    else:

        total_nodes = 0
        tree_count = 0
        mean_depth = np.nan

    timing_results.append({

        "model_id": model_id,

        "candidate_role": role,

        "feature_count": len(features),

        "model_size_mib": model_size,

        "tree_count": tree_count,

        "total_nodes": total_nodes,

        "mean_tree_depth": mean_depth,

        "median_prediction_seconds":
            median_prediction_time,

        "median_probability_seconds":
            median_probability_time,

        "predictions_per_second":

            len(test)
            / max(median_prediction_time, 1e-12),

        "probability_rows_per_second":

            len(test)
            / max(median_probability_time, 1e-12),

        "timing_repeats": TIMING_REPEATS
    })

    probability_store[model_id] = probabilities.copy()

    for config in configs:

        operating_point = config["operating_point"]

        threshold = config["threshold"]

        if threshold is None:

            predictions = default_predictions.copy()

            validation_predictions = (
                validation_default
            )

        else:

            predictions = (

                probabilities >= threshold

            ).astype("int8")

            validation_predictions = (

                validation_probabilities >= threshold

            ).astype("int8")

        validation_f1 = f1_score(

            validation["Target"],

            validation_predictions,

            zero_division=0
        )

        if threshold is not None:

            reference = thresholds[

                (
                    thresholds["candidate_role"]
                    == role
                )

                & (

                    thresholds["threshold"]
                    == threshold
                )
            ]

            assert not reference.empty

            assert np.isclose(

                reference["f1_score"].to_numpy(),

                validation_f1,

                atol=1e-7,

                rtol=0

            ).any(), (
                f"Threshold validation mismatch: {role}"
            )

        config_id = (

            model_id

            + "_"

            + operating_point.lower().replace(" ", "_")
        )

        prediction_store[config_id] = (
            predictions.copy()
        )

        metadata = {

            "config_id": config_id,

            "model_id": model_id,

            "candidate_role": role,

            "model": config["model"],

            "strategy": config["strategy"],

            "subset": config["subset"],

            "feature_count": len(features),

            "operating_point": operating_point,

            "threshold": threshold,

            "model_file": filename,

            "validation_f1": validation_f1
        }

        populations = {

            "Full test": np.ones(
                len(test),
                dtype=bool
            ),

            "Subset nonoverlap":

                nonoverlap_masks[
                    config["subset"]
                ],

            "Common nonoverlap":

                common_mask
        }

        for population, mask in populations.items():

            evaluation_data = test.loc[mask]

            if evaluation_data[
                "Target"
            ].nunique() != 2:

                print(
                    f"Skipping {population}: "
                    "both classes are not represented."
                )

                continue

            result, attacks = evaluate(

                evaluation_data,

                predictions[mask],

                probabilities[mask],

                {
                    **metadata,

                    "population": population
                }
            )

            result["validation_test_f1_gap"] = (

                validation_f1

                - result["f1_score"]
            )

            results.append(result)

            attack_results.extend(attacks)

            if population == "Full test":

                print(

                    f"{operating_point} | "

                    f"Accuracy={result['accuracy']:.6f} | "

                    f"F1={result['f1_score']:.6f} | "

                    f"Recall={result['recall']:.6f} | "

                    f"FPR={result['false_positive_rate']:.6f}"
                )

        errors = predictions != y_test

        error_records.append(

            pd.DataFrame({

                "config_id": config_id,

                "test_row_id":
                    np.flatnonzero(errors),

                "attack_type":
                    test.loc[
                        errors,
                        "Attack_Type"
                    ].to_numpy(),

                "source_file":
                    test.loc[
                        errors,
                        "Source_File"
                    ].to_numpy(),

                "actual":
                    y_test[errors],

                "prediction":
                    predictions[errors],

                "attack_probability":
                    probabilities[errors]
            })
        )

        report = classification_report(

            y_test,

            predictions,

            labels=[0, 1],

            target_names=[
                "Benign",
                "Malicious"
            ],

            output_dict=True,

            zero_division=0
        )

        pd.DataFrame(report).T.to_csv(

            TABLE_DIR /

            f"final_report_{config_id}.csv"
        )

    del model, X_test, X_validation


# ==========================================
# 13. EXPORT FINAL RESULT TABLES
# ==========================================

results_df = pd.DataFrame(results)

attack_df = pd.DataFrame(attack_results)

timing_df = pd.DataFrame(timing_results)

full_results = results_df[

    results_df["population"] == "Full test"

].copy()

assert len(full_results) == 27

assert not full_results[
    "config_id"
].duplicated().any()

assert (

    full_results["TN"]

    + full_results["FP"]

    + full_results["FN"]

    + full_results["TP"]

    == len(test)

).all()

results_df.to_csv(

    TABLE_DIR / "final_model_results.csv",

    index=False
)

full_results.to_csv(

    TABLE_DIR / "final_full_test_results.csv",

    index=False
)

attack_df.to_csv(

    TABLE_DIR / "final_attack_results.csv",

    index=False
)

timing_df.to_csv(

    TABLE_DIR / "final_computational_cost.csv",

    index=False
)

error_df = pd.concat(
    error_records,
    ignore_index=True
)

error_df["error_type"] = np.where(

    error_df["actual"] == 1,

    "False Negative",

    "False Positive"
)

error_df.to_csv(

    TABLE_DIR / "final_misclassified_flows.csv",

    index=False
)


# ==========================================
# 14. FREEZE PRIMARY OPERATING PRIORITIES
# ==========================================

# These choices depend exclusively on the
# validation results, never on test rankings.

best_f1 = thresholds[

    thresholds["objective"]
    == "Maximum validation F1"

].sort_values(

    ["f1_score", "false_positive_rate"],

    ascending=[False, True]
).iloc[0]

best_recall = thresholds[

    thresholds["objective"]
    == "Maximum macro recall under FPR limit"

].sort_values(

    [

        "macro_attack_recall_support30",

        "f1_score",

        "false_positive_rate"
    ],

    ascending=[False, False, True]
).iloc[0]

primary_roles = [

    (
        "Maximum overall F1",

        best_f1["candidate_role"],

        "F1 Optimized"
    ),

    (
        "Maximum attack-category coverage",

        best_recall["candidate_role"],

        "Recall Optimized"
    ),

    (
        "Minimum false alarms",

        "Lowest False Positive Rate",

        "Default"
    ),

    (
        "Compact interpretable classifier",

        "Compact Decision Tree",

        "Default"
    )
]

primary_results = []

for priority, role, operating_point in primary_roles:

    row = full_results[

        (full_results["candidate_role"] == role)

        & (

            full_results["operating_point"]
            == operating_point
        )
    ]

    assert len(row) == 1

    record = row.iloc[0].to_dict()

    record["operating_priority"] = priority

    primary_results.append(record)

primary_df = pd.DataFrame(primary_results)

primary_df.to_csv(

    TABLE_DIR / "final_primary_models.csv",

    index=False
)


# ==========================================
# 15. PAIRED MODEL COMPARISONS
# ==========================================

# McNemar exact binomial test.
# Treat p-values as exploratory because
# observations within sessions may be correlated.

comparisons = [

    (
        "B2_default",

        "B3_default",

        "Baseline DT versus baseline RF"
    ),

    (
        "M1_default",

        "M3_default",

        "Best overall DT versus best overall RF"
    ),

    (
        "M3_default",

        "M5_default",

        "Unweighted versus balanced RF, 10 features"
    ),

    (
        "M8_f1_optimized",

        "M8_recall_optimized",

        "Subtype RF operating threshold comparison"
    )
]

paired_rows = []

for first_id, second_id, description in comparisons:

    first_correct = (

        prediction_store[first_id] == y_test
    )

    second_correct = (

        prediction_store[second_id] == y_test
    )

    first_only = int(

        (first_correct & ~second_correct).sum()
    )

    second_only = int(

        (~first_correct & second_correct).sum()
    )

    discordant = first_only + second_only

    p_value = (

        binomtest(

            first_only,

            discordant,

            p=0.5,

            alternative="two-sided"

        ).pvalue

        if discordant else 1.0
    )

    paired_rows.append({

        "comparison": description,

        "first_config": first_id,

        "second_config": second_id,

        "first_correct_second_wrong":
            first_only,

        "first_wrong_second_correct":
            second_only,

        "accuracy_difference_pp":

            (

                second_correct.mean()

                - first_correct.mean()

            ) * 100,

        "mcnemar_exact_p_value":
            p_value
    })

paired_df = pd.DataFrame(paired_rows)

# Holm adjustment for the four comparisons.

pvalues = paired_df[
    "mcnemar_exact_p_value"
].to_numpy()

order = np.argsort(pvalues)

adjusted = np.empty(len(pvalues))

running_max = 0.0

for rank, index in enumerate(order):

    value = (

        len(pvalues) - rank

    ) * pvalues[index]

    running_max = max(
        running_max,
        value
    )

    adjusted[index] = min(
        running_max,
        1.0
    )

paired_df["holm_adjusted_p_value"] = adjusted

paired_df.to_csv(

    TABLE_DIR / "final_paired_comparisons.csv",

    index=False
)


# ==========================================
# 16. CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(

    2,

    2,

    figsize=(13, 11)
)

for ax, row in zip(

    axes.ravel(),

    primary_df.itertuples()
):

    cm = np.array([

        [row.TN, row.FP],

        [row.FN, row.TP]
    ])

    sns.heatmap(

        cm,

        annot=True,

        fmt=",d",

        cmap="Blues",

        cbar=False,

        xticklabels=[
            "Benign",
            "Malicious"
        ],

        yticklabels=[
            "Benign",
            "Malicious"
        ],

        ax=ax
    )

    ax.set_title(

        f"{row.operating_priority}\n"

        f"{row.config_id}"
    )

    ax.set_xlabel("Predicted class")

    ax.set_ylabel("Actual class")

fig.suptitle(

    "Final Held-Out Test Confusion Matrices"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "e7_final_confusion_matrices.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 17. BASELINE VS FINAL PERFORMANCE
# ==========================================

default_results = full_results[

    full_results["operating_point"]
    == "Default"

].copy()

for metric in [

    "accuracy",

    "f1_score",

    "recall",

    "false_positive_rate",

    "macro_attack_recall_support30",

    "bot_recall"
]:

    plot_data = default_results.sort_values(

        "model_id"
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    bars = ax.bar(

        plot_data["model_id"],

        plot_data[metric] * 100
    )

    ax.bar_label(

        bars,

        fmt="%.3f",

        fontsize=8,

        padding=3
    )

    ax.set_title(

        f"Final Test: "

        f"{metric.replace('_', ' ').title()}"
    )

    ax.set_ylabel("Percentage (%)")

    ax.margins(y=0.18)

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        f"e7_final_{metric}.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 18. FINAL ROC CURVES
# ==========================================

roc_models = [

    "B2", "B3", "M2", "M3", "M5", "M8"
]

fig, ax = plt.subplots(
    figsize=(9, 7)
)

for model_id in roc_models:

    probabilities = probability_store[
        model_id
    ]

    fpr, tpr, _ = roc_curve(

        y_test,

        probabilities
    )

    auc = roc_auc_score(

        y_test,

        probabilities
    )

    ax.plot(

        fpr,

        tpr,

        label=f"{model_id} (AUC={auc:.5f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

ax.set_xlabel("False Positive Rate")

ax.set_ylabel("True Positive Rate")

ax.set_title("Final Test ROC Curves")

ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "e7_final_roc_curves.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 19. PRECISION-RECALL CURVES
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 7)
)

for model_id in roc_models:

    probabilities = probability_store[
        model_id
    ]

    precision, recall, _ = (

        precision_recall_curve(

            y_test,

            probabilities
        )
    )

    ap = average_precision_score(

        y_test,

        probabilities
    )

    ax.plot(

        recall,

        precision,

        label=f"{model_id} (AP={ap:.5f})"
    )

ax.axhline(

    y=y_test.mean(),

    linestyle="--",

    color="gray",

    label="Positive-class prevalence"
)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.set_title(

    "Final Test Precision-Recall Curves"
)

ax.legend(loc="lower left")

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /

    "e7_final_precision_recall.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 20. ATTACK-SPECIFIC HEATMAP
# ==========================================

primary_attacks = attack_df[

    (

        attack_df["population"]

        == "Full test"
    )

    & (

        attack_df["config_id"]

        .isin(primary_df["config_id"])
    )
].copy()

matrix = primary_attacks.pivot(

    index="attack_type",

    columns="config_id",

    values="recall"
)

fig, ax = plt.subplots(

    figsize=(12, 9)
)

sns.heatmap(

    matrix * 100,

    annot=True,

    fmt=".2f",

    cmap="RdYlGn",

    vmin=0,

    vmax=100,

    linewidths=0.5,

    cbar_kws={
        "label": "Recall (%)"
    },

    ax=ax
)

ax.set_title(

    "Final Test Attack-Specific Recall"
)

ax.set_xlabel("Model configuration")

ax.set_ylabel("Attack category")

plt.xticks(
    rotation=30,
    ha="right"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /

    "e7_final_attack_heatmap.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 21. ATTACK CONFIDENCE INTERVALS
# ==========================================

for config_id, group in primary_attacks.groupby(

    "config_id"
):

    group = group.sort_values("recall")

    positions = np.arange(len(group))

    lower = np.maximum(

        0,

        group["recall"] - group["ci_lower"]
    )

    upper = np.maximum(

        0,

        group["ci_upper"] - group["recall"]
    )

    labels = [

        f"{r.attack_type} (n={r.support})"

        for r in group.itertuples()
    ]

    fig, ax = plt.subplots(

        figsize=(10, 8)
    )

    ax.errorbar(

        group["recall"] * 100,

        positions,

        xerr=[

            lower * 100,

            upper * 100
        ],

        fmt="o",

        capsize=4
    )

    ax.set_yticks(
        positions,
        labels
    )

    ax.set_xlim(0, 105)

    ax.set_xlabel(

        "Recall (%) with 95% Wilson interval"
    )

    ax.set_title(

        f"Final Attack Detection: {config_id}"
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        f"e7_confidence_{config_id}.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 22. VALIDATION VS TEST GENERALIZATION
# ==========================================

plot_data = primary_df.copy()

plot_data["Validation"] = (

    plot_data["validation_f1"] * 100
)

plot_data["Test"] = (

    plot_data["f1_score"] * 100
)

ax = plot_data.set_index(

    "config_id"

)[

    ["Validation", "Test"]

].plot(

    kind="bar",

    figsize=(11, 6),

    rot=20
)

ax.set_ylabel("F1-score (%)")

ax.set_title(

    "Validation versus Final Test Performance"
)

ax.set_ylim(0, 110)

for container in ax.containers:

    ax.bar_label(

        container,

        fmt="%.4f",

        fontsize=8,

        padding=3
    )

plt.tight_layout()

plt.savefig(

    FIGURE_DIR /

    "e7_validation_vs_test.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================
# 23. FALSE ALARM VS ATTACK COVERAGE
# ==========================================

candidate_results = full_results[

    full_results["model_id"].str.startswith("M")
]

fig, ax = plt.subplots(

    figsize=(11, 7)
)

sns.scatterplot(

    data=candidate_results,

    x=candidate_results[

        "false_positive_rate"

    ] * 100,

    y=candidate_results[

        "macro_attack_recall_support30"

    ] * 100,

    hue="model",

    style="operating_point",

    size="feature_count",

    sizes=(40, 200),

    ax=ax
)

ax.axvline(

    FPR_LIMIT * 100,

    color="gray",

    linestyle="--",

    label="Validation FPR target"
)

ax.set_xlabel("False Positive Rate (%)")

ax.set_ylabel("Supported Macro Attack Recall (%)")

ax.set_title(

    "Final Operating-Point Trade-Off"
)

ax.legend(
    fontsize=8,
    loc="best"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /

    "e7_final_recall_fpr_tradeoff.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 24. COMPUTATIONAL COST FIGURES
# ==========================================

for metric in [

    "model_size_mib",

    "median_prediction_seconds",

    "predictions_per_second",

    "total_nodes"
]:

    fig, ax = plt.subplots(

        figsize=(11, 6)
    )

    bars = ax.bar(

        timing_df["model_id"],

        timing_df[metric]
    )

    ax.bar_label(

        bars,

        fmt="%.3g",

        fontsize=8,

        padding=3
    )

    ax.set_title(

        metric.replace("_", " ").title()
    )

    ax.margins(y=0.18)

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        f"e7_cost_{metric}.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 25. TEST INTEGRITY AND REPRODUCIBILITY
# ==========================================

audit = {

    "partition_overlap":
        partition_audit,

    "test_records":
        len(test),

    "test_benign":
        int((y_test == 0).sum()),

    "test_malicious":
        int((y_test == 1).sum()),

    "common_nonoverlap_records":
        int(common_mask.sum()),

    "model_files":
        len(model_checksums),

    "full_test_configurations":
        len(full_results),

    "model_training_performed":
        False,

    "threshold_tuning_on_test":
        False,

    "raw_day_experiments_may_reuse_records":
        True,

    "test_sha256":

        file_sha256(
            DATA_DIR / "test.parquet"
        ),

    "platform":
        platform.platform(),

    "processor":
        platform.processor()
}

with open(

    TABLE_DIR / "final_evaluation_audit.json",

    "w",

    encoding="utf-8"
) as file:

    json.dump(

        audit,

        file,

        indent=4
    )


# ==========================================
# 26. FINAL TERMINAL SUMMARY
# ==========================================

display_columns = [

    "model_id",

    "operating_point",

    "feature_count",

    "accuracy",

    "f1_score",

    "recall",

    "false_positive_rate",

    "macro_attack_recall_support30",

    "bot_recall",

    "FP",

    "FN"
]

print("\n" + "=" * 70)

print("FINAL TEST RESULTS: ALL CONFIGURATIONS")

print("=" * 70)

print(

    full_results[display_columns]

    .to_string(

        index=False,

        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nVALIDATION-SELECTED PRIMARY MODELS")

print(

    primary_df[[

        "operating_priority",

        "config_id",

        "feature_count",

        "threshold",

        "accuracy",

        "f1_score",

        "recall",

        "false_positive_rate",

        "bot_recall",

        "FP",

        "FN"

    ]].to_string(index=False)
)

print("\nFINAL COMPUTATIONAL COST")

print(

    timing_df.to_string(index=False)
)

print("\nPAIRED COMPARISONS")

print(

    paired_df.to_string(index=False)
)

print("\n" + "=" * 70)

print("FINAL HELD-OUT EVALUATION COMPLETED")

print("=" * 70)

print(f"\nTest records: {len(test):,}")

print(

    f"Evaluated configurations: "

    f"{len(full_results)}"
)

print(

    f"Unique fitted models: "

    f"{len(model_checksums)}"
)

print("\nNo model retraining was performed.")

print("No thresholds were optimized on test data.")

print("\nResults:", TABLE_DIR)

print("Figures:", FIGURE_DIR)

print(

    "\nMachine learning implementation completed."
)
