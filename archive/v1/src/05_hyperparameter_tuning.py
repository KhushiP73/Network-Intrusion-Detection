from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    classification_report
)

# Project configuration

ROOT = Path(__file__).resolve().parents[1]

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

RANDOM_STATE = 42

DT_ITERATIONS = 15
RF_ITERATIONS = 12
CV_FOLDS = 3

print("=" * 65)
print("EXPERIMENT E2B: HYPERPARAMETER TUNING")
print("=" * 65)

# Load existing datasets

with open(
    DATA_DIR / "feature_columns.json",
    encoding="utf-8"
) as file:
    features = json.load(file)

train = pd.read_parquet(
    DATA_DIR / "train.parquet",
    columns=features + ["Target"]
)

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet",
    columns=features + ["Target"]
)

X_train = train[features]
y_train = train["Target"]

X_val = validation[features]
y_val = validation["Target"]

assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

print(f"\nTraining observations: {len(train):,}")
print(f"Validation observations: {len(validation):,}")
print(f"Input features: {len(features)}")

# Define stratified cross-validation

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Define hyperparameter search spaces

dt_parameters = {
    "criterion": ["gini", "entropy"],

    "max_depth": [
        5, 8, 10, 15, 20, 25, None
    ],

    "min_samples_split": [
        2, 5, 10, 20, 50
    ],

    "min_samples_leaf": [
        1, 2, 5, 10, 20
    ],

    "ccp_alpha": [
        0.0,
        0.000001,
        0.00001,
        0.0001
    ]
}

rf_parameters = {
    "n_estimators": [
        50, 100, 150, 200
    ],

    "criterion": ["gini", "entropy"],

    "max_depth": [
        5, 8, 10, 15, 20, 25, None
    ],

    "min_samples_split": [
        2, 5, 10, 20, 50
    ],

    "min_samples_leaf": [
        1, 2, 5, 10, 20
    ],

    "max_features": [
        "sqrt", "log2", 0.5
    ]
}

# Model and search configurations

experiments = {
    "Decision Tree": {
        "estimator": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

        "parameters": dt_parameters,
        "iterations": DT_ITERATIONS
    },

    "Random Forest": {
        "estimator": RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "parameters": rf_parameters,
        "iterations": RF_ITERATIONS
    }
}

# Define evaluation metrics

def evaluate(model, X, y):

    start = perf_counter()

    predictions = model.predict(X)

    prediction_time = (
        perf_counter() - start
    )

    probabilities = model.predict_proba(
        X
    )[:, list(model.classes_).index(1)]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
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

        "false_positive_rate":
            fp / (fp + tn),

        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "average_precision":
            average_precision_score(
                y, probabilities
            ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "prediction_time_seconds":
            prediction_time
    }

# Run randomized searches

results = []
best_configurations = {}

for name, config in experiments.items():

    print("\n" + "=" * 65)
    print(f"OPTIMIZING: {name}")
    print("=" * 65)

    safe_name = name.lower().replace(
        " ", "_"
    )

    search = RandomizedSearchCV(
        estimator=config["estimator"],

        param_distributions=
            config["parameters"],

        n_iter=config["iterations"],

        scoring={
            "f1": "f1",
            "recall": "recall",
            "precision": "precision",
            "accuracy": "accuracy"
        },

        refit="f1",

        cv=cv,

        n_jobs=1,

        random_state=RANDOM_STATE,
        verbose=2,
        return_train_score=True,
        error_score="raise"
    )

    search_start = perf_counter()

    search.fit(
        X_train,
        y_train
    )

    total_search_time = (
        perf_counter() - search_start
    )

    best_model = search.best_estimator_

    best_configurations[name] = (
        search.best_params_
    )

    cv_results = pd.DataFrame(
        search.cv_results_
    )

    cv_results.to_csv(
        TABLE_DIR /
        f"{safe_name}_cv_results.csv",
        index=False
    )

    print("\nBest parameters:")

    print(
        json.dumps(
            search.best_params_,
            indent=4
        )
    )

    best_index = search.best_index_

    cv_mean = search.best_score_

    cv_std = cv_results.loc[
        best_index,
        "std_test_f1"
    ]

    print(f"Mean CV F1: {cv_mean:.6f}")
    print(f"CV F1 standard deviation: {cv_std:.6f}")

    train_metrics = evaluate(
        best_model,
        X_train,
        y_train
    )

    val_metrics = evaluate(
        best_model,
        X_val,
        y_val
    )

    f1_gap = (
        train_metrics["f1_score"]
        - val_metrics["f1_score"]
    )

    if name == "Decision Tree":

        mean_depth = best_model.get_depth()

        total_nodes = (
            best_model.tree_.node_count
        )

        number_of_trees = 1

    else:

        mean_depth = np.mean([
            tree.get_depth()
            for tree in
            best_model.estimators_
        ])

        total_nodes = sum(
            tree.tree_.node_count
            for tree in
            best_model.estimators_
        )

        number_of_trees = len(
            best_model.estimators_
        )

    model_path = (
        MODEL_DIR /
        f"{safe_name}_tuned.joblib"
    )

    joblib.dump(
        best_model,
        model_path
    )

    results.append({

        "model": name,

        "configuration": "Tuned",

        "cv_mean_f1": cv_mean,

        "cv_std_f1": cv_std,

        **{
            f"train_{key}": value
            for key, value in
            train_metrics.items()
        },

        **{
            f"validation_{key}": value
            for key, value in
            val_metrics.items()
        },

        "f1_gap": f1_gap,

        "training_time_seconds":
            search.refit_time_,

        "total_search_time_seconds":
            total_search_time,

        "prediction_time_seconds":
            val_metrics[
                "prediction_time_seconds"
            ],

        "number_of_trees":
            number_of_trees,

        "mean_tree_depth":
            mean_depth,

        "total_nodes":
            total_nodes,

        "model_size_mib":
            model_path.stat().st_size
            / (1024 ** 2)
    })

    print(
        f"\nValidation accuracy: "
        f"{val_metrics['accuracy']:.6f}"
    )

    print(
        f"Validation F1: "
        f"{val_metrics['f1_score']:.6f}"
    )

    print(
        f"Validation recall: "
        f"{val_metrics['recall']:.6f}"
    )

    print(
        f"Validation FPR: "
        f"{val_metrics['false_positive_rate']:.6f}"
    )

    print(f"F1 gap: {f1_gap:.6f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_val,
            best_model.predict(X_val),
            labels=[0, 1],
            target_names=[
                "Benign",
                "Malicious"
            ],
            digits=6,
            zero_division=0
        )
    )

# Save tuned-model results

tuned_results = pd.DataFrame(results)

tuned_results.to_csv(
    TABLE_DIR /
    "tuned_model_results.csv",
    index=False
)

with open(
    TABLE_DIR / "best_hyperparameters.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_configurations,
        file,
        indent=4
    )

# Compare baseline and tuned models

baseline = pd.read_csv(
    TABLE_DIR /
    "baseline_model_results.csv"
)

baseline = baseline[
    baseline["model"].isin([
        "Decision Tree",
        "Random Forest"
    ])
].copy()

baseline["configuration"] = "Baseline"

baseline_complexity = pd.read_csv(
    TABLE_DIR /
    "baseline_model_complexity.csv"
)

baseline = baseline.merge(
    baseline_complexity,
    on="model",
    how="left"
)

comparison = pd.concat(
    [baseline, tuned_results],
    ignore_index=True
)

comparison["experiment"] = (
    comparison["model"]
    + " - "
    + comparison["configuration"]
)

comparison.to_csv(
    TABLE_DIR /
    "baseline_vs_tuned_results.csv",
    index=False
)

display_columns = [
    "model",
    "configuration",
    "validation_accuracy",
    "validation_recall",
    "validation_f1_score",
    "validation_false_positive_rate",
    "f1_gap",
    "mean_tree_depth",
    "total_nodes"
]

print("\nBASELINE VS TUNED")

print(
    comparison[display_columns]
    .to_string(index=False)
)

# Generate comparative plots

plot_metrics = [

    (
        "validation_f1_score",
        "Validation F1-score",
        "22_tuned_f1_comparison.png",
        100
    ),

    (
        "validation_false_positive_rate",
        "False Positive Rate (%)",
        "23_tuned_fpr_comparison.png",
        100
    ),

    (
        "f1_gap",
        "F1 Generalization Gap (pp)",
        "24_tuned_generalization_gap.png",
        100
    ),

    (
        "mean_tree_depth",
        "Mean Tree Depth",
        "25_tuned_tree_depth.png",
        1
    ),

    (
        "total_nodes",
        "Total Tree Nodes",
        "26_tuned_model_complexity.png",
        1
    ),

    (
        "prediction_time_seconds",
        "Prediction Time (seconds)",
        "27_tuned_prediction_time.png",
        1
    )
]

for metric, title, filename, multiplier in (
    plot_metrics
):

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    values = (
        comparison[metric] * multiplier
    )

    colors = [
        "steelblue"
        if config == "Baseline"
        else "seagreen"

        for config in
        comparison["configuration"]
    ]

    bars = ax.bar(
        comparison["experiment"],
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        fontsize=9,
        padding=3
    )

    ax.set_title(title)

    ax.tick_params(
        axis="x",
        labelrotation=15
    )

    ax.margins(y=0.20)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\nHYPERPARAMETER OPTIMIZATION COMPLETED")

print("\nThe test dataset remains unused.")
