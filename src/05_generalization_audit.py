from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "models"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

with open(
    DATA_DIR / "feature_columns.json",
    encoding="utf-8"
) as file:
    features = json.load(file)

train = pd.read_parquet(
    DATA_DIR / "train.parquet"
)

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet"
)

print("=" * 65)
print("EXPERIMENT E2C: GENERALIZATION AUDIT")
print("=" * 65)

#  Identify capture day

def get_day(data):

    return data["Source_File"].str.extract(
        r"(Monday|Tuesday|Wednesday|Thursday|Friday)",
        flags=2,
        expand=False
    ).str.lower()


train_days = get_day(train)
validation_days = get_day(validation)

if train_days.isna().any():
    raise ValueError(
        "Could not identify training capture days."
    )

if validation_days.isna().any():
    raise ValueError(
        "Could not identify validation capture days."
    )


# Create source-day holdout

day_train = train.loc[
    train_days != "friday"
].copy()

day_val = validation.loc[
    validation_days == "friday"
].copy()

assert len(day_train) > 0
assert len(day_val) > 0

assert set(day_train["Target"].unique()) == {0, 1}
assert set(day_val["Target"].unique()) == {0, 1}

print(
    f"\nMonday-Thursday training: "
    f"{len(day_train):,}"
)

print(
    f"Friday evaluation: "
    f"{len(day_val):,}"
)

print("\nTraining attack categories:")
print(day_train["Attack_Type"].value_counts())

print("\nFriday attack categories:")
print(day_val["Attack_Type"].value_counts())


# Identify unseen attack categories

training_attacks = set(
    day_train.loc[
        day_train["Target"] == 1,
        "Attack_Type"
    ]
)

evaluation_attacks = set(
    day_val.loc[
        day_val["Target"] == 1,
        "Attack_Type"
    ]
)

unseen_attacks = (
    evaluation_attacks
    - training_attacks
)

print("\nUnseen attack categories:")

print(sorted(unseen_attacks))


# Define fresh baseline models

models = {

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

results = []
attack_results = []


#  Evaluation function

def run_experiment(
    model_name,
    estimator,
    train_data,
    eval_data,
    selected_features,
    experiment_name
):

    model = clone(estimator)

    X_train = train_data[selected_features]
    y_train = train_data["Target"]

    X_eval = eval_data[selected_features]
    y_eval = eval_data["Target"]

    # Check overlap in model-input representation
    train_hashes = pd.util.hash_pandas_object(
        X_train.astype("float32"),
        index=False
    )

    eval_hashes = pd.util.hash_pandas_object(
        X_eval.astype("float32"),
        index=False
    )

    overlap_rows = int(
        eval_hashes.isin(train_hashes).sum()
    )

    overlap_mask = eval_hashes.isin(train_hashes)

    eval_data = eval_data.loc[
        ~overlap_mask
    ].copy()

    X_eval = eval_data[selected_features]
    y_eval = eval_data["Target"]

    assert len(X_eval) > 0
    assert set(y_eval.unique()) == {0, 1}

    remaining_hashes = pd.util.hash_pandas_object(
        X_eval.astype("float32"),
        index=False
    )

    assert not remaining_hashes.isin(
        train_hashes
    ).any()

    print(
        f"Overlapping evaluation records removed: "
        f"{overlap_rows:,}"
    )

    start = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start

    train_predictions = model.predict(X_train)

    predictions = model.predict(X_eval)

    tn, fp, fn, tp = confusion_matrix(
        y_eval,
        predictions,
        labels=[0, 1]
    ).ravel()

    train_f1 = f1_score(
        y_train,
        train_predictions,
        zero_division=0
    )

    eval_f1 = f1_score(
        y_eval,
        predictions,
        zero_division=0
    )

    result = {

        "model": model_name,

        "experiment": experiment_name,

        "training_records": len(train_data),

        "evaluation_records": len(eval_data),

        "feature_count":
            len(selected_features),

        "overlapping_input_rows": 0,

        "overlap_rows_removed": overlap_rows,

        "training_accuracy":
            accuracy_score(
                y_train,
                train_predictions
            ),

        "evaluation_accuracy":
            accuracy_score(
                y_eval,
                predictions
            ),

        "precision":
            precision_score(
                y_eval,
                predictions,
                zero_division=0
            ),

        "recall":
            recall_score(
                y_eval,
                predictions,
                zero_division=0
            ),

        "f1_score": eval_f1,

        "false_positive_rate":
            fp / (fp + tn),

        "f1_gap":
            train_f1 - eval_f1,

        "training_time_seconds":
            training_time,

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    results.append(result)

    evaluated = pd.DataFrame({

        "attack_type":
            eval_data["Attack_Type"].to_numpy(),

        "actual":
            y_eval.to_numpy(),

        "prediction":
            predictions
    })

    for attack, group in evaluated[
        evaluated["actual"] == 1
    ].groupby("attack_type"):

        detected = int(
            group["prediction"].sum()
        )

        attack_results.append({
            "model": model_name,
            "experiment": experiment_name,
            "attack_type": attack,
            "support": len(group),
            "detected": detected,
            "missed": len(group) - detected,
            "recall": detected / len(group)
        })

    print(f"\n{model_name} | {experiment_name}")

    print(
        f"Accuracy: "
        f"{result['evaluation_accuracy']:.6f}"
    )

    print(
        f"Recall: "
        f"{result['recall']:.6f}"
    )

    print(
        f"F1-score: "
        f"{result['f1_score']:.6f}"
    )

    print(
        f"False positive rate: "
        f"{result['false_positive_rate']:.6f}"
    )

    print(
        f"Overlapping inputs: "
        f"{overlap_rows}"
    )
    print("Remaining train-evaluation overlap: 0")

    return model


# Source-day generalization

for name, estimator in models.items():

    run_experiment(
        name,
        estimator,
        day_train,
        day_val,
        features,
        "Friday holdout"
    )


# Experiment 

port_features = [
    feature for feature in features

    if feature.strip().lower() in {
        "destination port",
        "dst port"
    }
]

without_port = [
    feature for feature in features
    if feature not in port_features
]

if port_features:

    print(
        "\nRemoving port features:",
        port_features
    )

    for name, estimator in models.items():

        run_experiment(
            name,
            estimator,
            train,
            validation,
            without_port,
            "Random split without destination port"
        )


# ==========================================
# 8. Ablation of most important feature
# ==========================================

for name, estimator in models.items():

    safe_name = name.lower().replace(
        " ", "_"
    )

    baseline = joblib.load(
        MODEL_DIR /
        f"{safe_name}_baseline.joblib"
    )

    importance = pd.Series(
        baseline.feature_importances_,
        index=features
    )

    top_feature = importance.idxmax()

    reduced_features = [
        feature for feature in features
        if feature != top_feature
    ]

    print(
        f"\n{name} top feature:",
        top_feature
    )

    run_experiment(
        name,
        estimator,
        train,
        validation,
        reduced_features,
        f"Without {top_feature}"
    )


# Export audit results

results_df = pd.DataFrame(results)

results_df.to_csv(
    TABLE_DIR /
    "generalization_audit_results.csv",
    index=False
)

attack_df = pd.DataFrame(
    attack_results
)

attack_df.to_csv(
    TABLE_DIR /
    "generalization_attack_results.csv",
    index=False
)

print("\nGENERALIZATION AUDIT SUMMARY")

print(
    results_df[[
        "model",
        "experiment",
        "evaluation_accuracy",
        "recall",
        "f1_score",
        "false_positive_rate",
        "overlapping_input_rows"
    ]].to_string(index=False)
)


# ==========================================
# 10. Compare random split and Friday holdout
# ==========================================

baseline = pd.read_csv(
    TABLE_DIR /
    "baseline_model_results.csv"
)

baseline = baseline[
    baseline["model"].isin(
        list(models.keys())
    )
]

group_results = results_df[
    results_df["experiment"]
    == "Friday holdout"
]

comparison = pd.DataFrame({

    "model":
        baseline["model"].to_numpy(),

    "Random split F1":
        baseline[
            "validation_f1_score"
        ].to_numpy()
})

comparison = comparison.merge(

    group_results[[
        "model",
        "f1_score"
    ]].rename(
        columns={
            "f1_score": "Friday holdout F1"
        }
    ),

    on="model"
)

comparison.to_csv(
    TABLE_DIR /
    "random_vs_day_holdout.csv",
    index=False
)

ax = comparison.set_index(
    "model"
).plot(
    kind="bar",
    figsize=(9, 6),
    rot=0,
    color=["steelblue", "coral"]
)

ax.set_ylabel("F1-score")
ax.set_title(
    "Random Split versus Source-Day Holdout"
)

ax.set_ylim(0, 1.12)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.4f",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    FIGURE_DIR /
    "28_source_day_generalization.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nGENERALIZATION AUDIT COMPLETED")
print("Reserved test dataset remains unused.")
