from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.dummy import DummyClassifier
from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
)
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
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

sns.set_theme(style="whitegrid")

print("=" * 65)
print("EXPERIMENT E1: BASELINE MODEL COMPARISON")
print("=" * 65)

# Load approved feature names

with open(
    DATA_DIR / "feature_columns.json",
    encoding="utf-8"
) as file:

    features = json.load(file)

forbidden_features = {
    "Target",
    "Label",
    "Attack_Type",
    "Source_File",
    "Feature_Hash"
}

assert features
assert not set(features) & forbidden_features

# Load training and validation datasets

train_df = pd.read_parquet(
    DATA_DIR / "train.parquet",
    columns=features + ["Target"]
)

validation_df = pd.read_parquet(
    DATA_DIR / "validation.parquet",
    columns=features + ["Target"]
)

X_train = train_df[features]
y_train = train_df["Target"]

X_validation = validation_df[features]
y_validation = validation_df["Target"]

assert set(y_train.unique()) == {0, 1}
assert set(y_validation.unique()) == {0, 1}

assert np.isfinite(
    X_train.to_numpy()
).all()

assert np.isfinite(
    X_validation.to_numpy()
).all()

print(f"\nTraining records: {len(X_train):,}")

print(
    f"Validation records: "
    f"{len(X_validation):,}"
)

print(f"Number of features: {len(features)}")

# Define baseline models

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

# Define evaluation function

def calculate_metrics(
    y_true,
    y_pred,
    y_probability
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    fpr = (
        fp / (fp + tn)
        if fp + tn > 0 else 0
    )

    fnr = (
        fn / (fn + tp)
        if fn + tp > 0 else 0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0 else 0
    )

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "false_positive_rate": fpr,

        "false_negative_rate": fnr,

        "specificity": specificity,

        "roc_auc": roc_auc_score(
            y_true,
            y_probability
        ),

        "average_precision":
            average_precision_score(
                y_true,
                y_probability
            ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

# Train and evaluate each model

results = []
prediction_store = {}

for model_name, model in models.items():

    print("\n" + "=" * 65)
    print(f"TRAINING: {model_name}")
    print("=" * 65)

    # Measure training time
    training_start = perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        perf_counter() - training_start
    )

    # Training predictions
    train_predictions = model.predict(
        X_train
    )

    positive_index = list(
        model.classes_
    ).index(1)

    train_probabilities = (
        model.predict_proba(X_train)[
            :, positive_index
        ]
    )

    # Measure validation prediction time
    prediction_start = perf_counter()

    validation_predictions = model.predict(
        X_validation
    )

    prediction_time = (
        perf_counter() - prediction_start
    )

    # Validation probability estimates
    validation_probabilities = (
        model.predict_proba(X_validation)[
            :, positive_index
        ]
    )

    train_metrics = calculate_metrics(
        y_train,
        train_predictions,
        train_probabilities
    )

    validation_metrics = calculate_metrics(
        y_validation,
        validation_predictions,
        validation_probabilities
    )

    f1_gap = (
        train_metrics["f1_score"]
        - validation_metrics["f1_score"]
    )

    accuracy_gap = (
        train_metrics["accuracy"]
        - validation_metrics["accuracy"]
    )

    # Save trained model
    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    model_path = (
        MODEL_DIR / f"{safe_name}_baseline.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    model_size_mb = (
        model_path.stat().st_size
        / (1024 ** 2)
    )

    # Record model results
    result = {
        "model": model_name,

        **{
            f"train_{key}": value
            for key, value in
            train_metrics.items()
        },

        **{
            f"validation_{key}": value
            for key, value in
            validation_metrics.items()
        },

        "accuracy_gap": accuracy_gap,
        "f1_gap": f1_gap,

        "training_time_seconds":
            training_time,

        "prediction_time_seconds":
            prediction_time,

        "predictions_per_second":
            len(X_validation)
            / max(prediction_time, 1e-12),

        "model_size_mib": model_size_mb
    }

    results.append(result)

    prediction_store[model_name] = {
        "predictions": validation_predictions,
        "probabilities": validation_probabilities
    }

    print(
        f"Training accuracy: "
        f"{train_metrics['accuracy']:.6f}"
    )

    print(
        f"Validation accuracy: "
        f"{validation_metrics['accuracy']:.6f}"
    )

    print(
        f"Validation precision: "
        f"{validation_metrics['precision']:.6f}"
    )

    print(
        f"Validation recall: "
        f"{validation_metrics['recall']:.6f}"
    )

    print(
        f"Validation F1-score: "
        f"{validation_metrics['f1_score']:.6f}"
    )

    print(
        f"False positive rate: "
        f"{validation_metrics['false_positive_rate']:.6f}"
    )

    print(f"F1 generalization gap: {f1_gap:.6f}")

    print(
        f"Training time: "
        f"{training_time:.4f} seconds"
    )

    print(
        f"Prediction time: "
        f"{prediction_time:.4f} seconds"
    )

    print("\nValidation classification report:")

    print(classification_report(
        y_validation,
        validation_predictions,
        labels=[0, 1],
        target_names=["Benign", "Malicious"],
        zero_division=0
    ))

    report = classification_report(
        y_validation,
        validation_predictions,
        labels=[0, 1],
        target_names=["Benign", "Malicious"],
        output_dict=True,
        digits=6,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        TABLE_DIR /
        f"{safe_name}_classification_report.csv"
    )

# Export baseline performance results

results_df = pd.DataFrame(results)

results_df.to_csv(
    TABLE_DIR / "baseline_model_results.csv",
    index=False
)

summary_columns = [
    "model",
    "validation_accuracy",
    "validation_precision",
    "validation_recall",
    "validation_f1_score",
    "validation_false_positive_rate",
    "training_time_seconds",
    "prediction_time_seconds",
    "f1_gap"
]

print("\nBASELINE MODEL COMPARISON")

print(
    results_df[summary_columns]
    .to_string(index=False)
)

# Generate confusion matrices

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5)
)

for ax, (name, values) in zip(
    axes,
    prediction_store.items()
):

    cm = confusion_matrix(
        y_validation,
        values["predictions"],
        labels=[0, 1]
    )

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

    ax.set_title(name)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

fig.suptitle(
    "Baseline Validation Confusion Matrices"
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR /
    "13_baseline_confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Compare validation metrics

metric_columns = [
    "validation_accuracy",
    "validation_precision",
    "validation_recall",
    "validation_f1_score"
]

metric_data = results_df.set_index(
    "model"
)[metric_columns].copy()

metric_data.columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]

ax = metric_data.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.75,
    rot=0
)

ax.set_ylabel("Score")
ax.set_ylim(0, 1.12)
ax.set_xlabel("")
ax.set_title(
    "Baseline Validation Performance"
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        fontsize=8,
        padding=2
    )

plt.legend(loc="upper center", ncol=4)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR /
    "14_baseline_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# False positive rate comparison

fig, ax = plt.subplots(
    figsize=(8, 5)
)

bars = ax.bar(
    results_df["model"],
    results_df[
        "validation_false_positive_rate"
    ] * 100,
    color=["gray", "steelblue", "seagreen"]
)

ax.bar_label(
    bars,
    fmt="%.4f%%",
    padding=3
)

ax.set_ylabel("False positive rate (%)")
ax.set_title("Baseline False Alarm Rates")

ax.set_ylim(
    0,
    max(
        0.01,
        results_df[
            "validation_false_positive_rate"
        ].max() * 120
    )
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR /
    "15_baseline_false_positive_rate.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Generalization gap analysis

generalization_data = results_df.set_index(
    "model"
)[
    ["train_f1_score", "validation_f1_score"]
].copy()

generalization_data.columns = [
    "Training F1",
    "Validation F1"
]

ax = generalization_data.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0,
    color=["steelblue", "coral"]
)

ax.set_ylim(0, 1.12)
ax.set_ylabel("F1-score")
ax.set_xlabel("")
ax.set_title(
    "Training versus Validation Performance"
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.4f",
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    FIGURE_DIR /
    "16_baseline_generalization.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ROC curves

fig, ax = plt.subplots(
    figsize=(8, 6)
)

for name, values in prediction_store.items():

    fpr, tpr, thresholds = roc_curve(
        y_validation,
        values["probabilities"]
    )

    auc = roc_auc_score(
        y_validation,
        values["probabilities"]
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC={auc:.4f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random ranking"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Validation ROC Curves")
ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR /
    "17_baseline_roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Precision-recall curves

fig, ax = plt.subplots(
    figsize=(8, 6)
)

for name, values in prediction_store.items():

    precision, recall, thresholds = (
        precision_recall_curve(
            y_validation,
            values["probabilities"]
        )
    )

    ap = average_precision_score(
        y_validation,
        values["probabilities"]
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{name} (AP={ap:.4f})"
    )

ax.axhline(
    y=y_validation.mean(),
    linestyle="--",
    color="gray",
    label="Positive-class prevalence"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title(
    "Validation Precision-Recall Curves"
)

ax.legend(loc="lower left")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR /
    "18_baseline_precision_recall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Computational cost comparison

for column, title, ylabel, filename in [

    (
        "training_time_seconds",
        "Model Training Time",
        "Time (seconds)",
        "19_baseline_training_time.png"
    ),

    (
        "prediction_time_seconds",
        "Validation Prediction Time",
        "Time (seconds)",
        "20_baseline_prediction_time.png"
    )
]:

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        results_df["model"],
        results_df[column],
        color=[
            "gray",
            "steelblue",
            "seagreen"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        max(
            0.001,
            results_df[column].max() * 1.2
        )
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# Feature importance analysis

for name in [
    "Decision Tree",
    "Random Forest"
]:

    model = models[name]

    importance_df = pd.DataFrame({
        "feature": features,
        "importance":
            model.feature_importances_
    })

    importance_df = (
        importance_df.sort_values(
            "importance",
            ascending=False
        )
    )

    safe_name = (
        name.lower()
        .replace(" ", "_")
    )

    importance_df.to_csv(
        TABLE_DIR /
        f"{safe_name}_feature_importance.csv",
        index=False
    )

    top_features = (
        importance_df.head(15)
        .sort_values(
            "importance",
            ascending=True
        )
    )

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.barh(
        top_features["feature"],
        top_features["importance"],
        color="steelblue"
    )

    ax.set_xlabel(
        "Mean decrease in impurity"
    )

    ax.set_title(
        f"Top 15 Features: {name}"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        f"baseline_{safe_name}_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# Decision Tree visualization

decision_tree = models["Decision Tree"]

fig, ax = plt.subplots(
    figsize=(24, 12)
)

plot_tree(
    decision_tree,
    feature_names=features,
    class_names=["Benign", "Malicious"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8,
    ax=ax
)

ax.set_title(
    "Baseline Decision Tree: First Four Levels"
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR /
    "21_baseline_decision_tree_structure.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Model complexity analysis

random_forest = models["Random Forest"]

complexity = pd.DataFrame([

    {
        "model": "Decision Tree",
        "number_of_trees": 1,
        "mean_tree_depth":
            decision_tree.get_depth(),
        "total_nodes":
            decision_tree.tree_.node_count,
        "total_leaves":
            decision_tree.get_n_leaves()
    },

    {
        "model": "Random Forest",

        "number_of_trees":
            len(random_forest.estimators_),

        "mean_tree_depth":
            np.mean([
                tree.get_depth()
                for tree in
                random_forest.estimators_
            ]),

        "total_nodes":
            sum(
                tree.tree_.node_count
                for tree in
                random_forest.estimators_
            ),

        "total_leaves":
            sum(
                tree.get_n_leaves()
                for tree in
                random_forest.estimators_
            )
    }

])

complexity.to_csv(
    TABLE_DIR /
    "baseline_model_complexity.csv",
    index=False
)

# Save model configurations

model_configurations = {
    name: model.get_params()
    for name, model in models.items()
}

with open(
    TABLE_DIR /
    "baseline_model_configurations.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        model_configurations,
        file,
        indent=4
    )

# Completion summary

print("BASELINE EXPERIMENT COMPLETED")

print("\nModel complexity:")
print(complexity.to_string(index=False))

print(f"\nModels saved to: {MODEL_DIR}")
print(f"Figures saved to: {FIGURE_DIR}")
print(f"Tables saved to: {TABLE_DIR}")

print("\nThe test dataset remains unused.")
