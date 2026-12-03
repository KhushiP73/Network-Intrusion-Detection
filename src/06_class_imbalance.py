from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.base import clone

from sklearn.utils.class_weight import (
    compute_class_weight
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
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

UNDERSAMPLING_RATIO = 2.0

WEIGHT_EXPONENT = 0.5

MIN_WEIGHT = 0.25
MAX_WEIGHT = 10.0

sns.set_theme(style="whitegrid")

print("=" * 65)
print("EXPERIMENT E3: CLASS IMBALANCE")
print("=" * 65)


# Load corrected datasets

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

X_train = train[features].astype("float32")
y_train = train["Target"]

X_val = validation[features].astype("float32")
y_val = validation["Target"]

assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

assert np.isfinite(
    X_train.to_numpy()
).all()

assert np.isfinite(
    X_val.to_numpy()
).all()

assert not set(features) & {
    "Target",
    "Attack_Type",
    "Source_File",
    "Label",
    "Feature_Hash"
}

print(f"\nTraining records: {len(train):,}")

print(
    f"Validation records: "
    f"{len(validation):,}"
)

print(f"Input features: {len(features)}")


# Enforce zero duplicate-input overlap

train_hashes = pd.util.hash_pandas_object(
    X_train,
    index=False
)

val_hashes = pd.util.hash_pandas_object(
    X_val,
    index=False
)

overlap = int(
    val_hashes.isin(train_hashes).sum()
)

if overlap > 0:

    raise ValueError(
        f"Leakage detected: {overlap} "
        "validation inputs overlap training. "
        "Run corrected preprocessing first."
    )

print("\nFloat32 overlap check: PASSED")


#  Examine original training distribution

binary_counts = (
    y_train.value_counts().sort_index()
)

print("\nOriginal binary distribution:")

print(binary_counts)

attack_counts = (
    train["Attack_Type"].value_counts()
)

print("\nOriginal attack distribution:")

print(attack_counts)

benign_count = int(
    (y_train == 0).sum()
)

malicious_count = int(
    (y_train == 1).sum()
)

imbalance_ratio = (
    benign_count / malicious_count
)

print(
    f"\nBenign-to-malicious ratio: "
    f"{imbalance_ratio:.4f}:1"
)


# Calculate binary class weights

binary_weights = compute_class_weight(

    class_weight="balanced",

    classes=np.array([0, 1]),

    y=y_train.to_numpy()
)

binary_weight_dict = {
    0: float(binary_weights[0]),
    1: float(binary_weights[1])
}

print("\nBalanced binary weights:")

print(binary_weight_dict)


# Create majority-undersampled data

benign = train[
    train["Target"] == 0
]

malicious = train[
    train["Target"] == 1
]

target_benign_count = min(

    len(benign),

    int(
        UNDERSAMPLING_RATIO
        * len(malicious)
    )
)

sampled_benign = benign.sample(

    n=target_benign_count,

    random_state=RANDOM_STATE,

    replace=False
)

undersampled = pd.concat(
    [sampled_benign, malicious],
    ignore_index=True
)

undersampled = undersampled.sample(

    frac=1,

    random_state=RANDOM_STATE

).reset_index(drop=True)

print("\nUndersampled class distribution:")

print(
    undersampled["Target"]
    .value_counts()
)

print(
    f"Undersampled training records: "
    f"{len(undersampled):,}"
)


# Calculate attack-subtype sample weights

number_of_categories = len(
    attack_counts
)

raw_attack_weights = (

    len(train)
    / (
        number_of_categories
        * attack_counts
    )

) ** WEIGHT_EXPONENT

clipped_attack_weights = (
    raw_attack_weights.clip(
        lower=MIN_WEIGHT,
        upper=MAX_WEIGHT
    )
)

attack_weights = (
    train["Attack_Type"]
    .map(clipped_attack_weights)
    .astype(float)
    .to_numpy()
)

normalization_factor = (
    attack_weights.mean()
)

attack_weights = (
    attack_weights
    / normalization_factor
)

assert np.isfinite(
    attack_weights
).all()

assert np.all(
    attack_weights > 0
)

weight_summary = pd.DataFrame({

    "attack_type":
        attack_counts.index,

    "training_count":
        attack_counts.values,

    "raw_weight":
        raw_attack_weights.values,

    "clipped_weight":
        clipped_attack_weights.values,

    "final_weight":
        clipped_attack_weights.values
        / normalization_factor
})

weight_summary.to_csv(

    TABLE_DIR /
    "attack_subtype_sample_weights.csv",

    index=False
)

print("\nAttack-subtype weighting:")

print(
    weight_summary.to_string(index=False)
)


# Define training strategies

strategies = {

    "Unweighted": {

        "training_data": train,

        "class_weight": None,

        "sample_weight": None
    },

    "Binary Balanced": {

        "training_data": train,

        "class_weight": "balanced",

        "sample_weight": None
    },

    "Undersampling 2:1": {

        "training_data": undersampled,

        "class_weight": None,

        "sample_weight": None
    },

    "Attack Subtype Weighted": {

        "training_data": train,

        "class_weight": None,

        "sample_weight": attack_weights
    }
}


# Load tuned model configurations

models = {

    "Decision Tree": clone(
        joblib.load(

            MODEL_DIR /
            "decision_tree_tuned.joblib"

        )
    ),

    "Random Forest": clone(
        joblib.load(

            MODEL_DIR /
            "random_forest_tuned.joblib"

        )
    )
}


# Evaluation function

def evaluate(
    model,
    X,
    y
):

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

        "false_negative_rate":
            fn / (fn + tp),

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

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp),

        "prediction_time_seconds":
            prediction_time
    }

    return metrics, predictions


# Run class imbalance experiments

results = []
attack_results = []
training_distributions = []

for model_name, estimator in models.items():

    for strategy_name, config in (
        strategies.items()
    ):

        print("\n" + "=" * 65)

        print(
            f"{model_name} | {strategy_name}"
        )

        print("=" * 65)

        model = clone(estimator)

        model.set_params(

            class_weight=
                config["class_weight"]

        )

        training_data = (
            config["training_data"]
        )

        X_fit = training_data[
            features
        ].astype("float32")

        y_fit = training_data["Target"]

        sample_weight = (
            config["sample_weight"]
        )

        start = perf_counter()

        model.fit(

            X_fit,

            y_fit,

            sample_weight=sample_weight
        )

        training_time = (
            perf_counter() - start
        )

        # Evaluate every model on the same
        # original corrected training reference.
        train_metrics, _ = evaluate(

            model,

            X_train,

            y_train
        )

        # Evaluate on the identical validation set.
        val_metrics, predictions = evaluate(

            model,

            X_val,

            y_val
        )

        evaluation = pd.DataFrame({

            "attack_type":
                validation[
                    "Attack_Type"
                ].to_numpy(),

            "actual":
                y_val.to_numpy(),

            "prediction":
                predictions
        })

        attack_recalls = []

        for attack, group in evaluation[
            evaluation["actual"] == 1
        ].groupby("attack_type"):

            total = len(group)

            detected = int(
                group["prediction"].sum()
            )

            recall = detected / total

            attack_recalls.append(recall)

            attack_results.append({

                "model": model_name,

                "strategy": strategy_name,

                "attack_type": attack,

                "support": total,

                "detected": detected,

                "missed": total - detected,

                "recall": recall
            })

        # Give each observed attack subtype
        # equal importance in this metric.

        macro_attack_recall = float(
            np.mean(attack_recalls)
        )

        # Additional summary excluding categories
        # with fewer than 30 validation observations.

        supported_attack_recalls = [

            row["recall"]

            for row in attack_results

            if (
                row["model"] == model_name

                and row["strategy"] == strategy_name

                and row["support"] >= 30
            )
        ]

        supported_macro_recall = (

            float(
                np.mean(supported_attack_recalls)
            )

            if supported_attack_recalls

            else np.nan
        )

        safe_model = (
            model_name.lower()
            .replace(" ", "_")
        )

        safe_strategy = (
            strategy_name.lower()
            .replace(" ", "_")
            .replace(":", "_")
        )

        model_path = (

            MODEL_DIR /

            f"{safe_model}_{safe_strategy}.joblib"
        )

        joblib.dump(
            model,
            model_path
        )

        if model_name == "Decision Tree":

            total_nodes = (
                model.tree_.node_count
            )

        else:

            total_nodes = sum(

                tree.tree_.node_count

                for tree in
                model.estimators_
            )

        record = {

            "model":
                model_name,

            "strategy":
                strategy_name,

            "training_records":
                len(training_data),

            "training_benign":
                int((y_fit == 0).sum()),

            "training_malicious":
                int((y_fit == 1).sum()),

            "validation_records":
                len(validation),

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

            "macro_attack_recall":
                macro_attack_recall,

            "macro_attack_recall_support30":
                supported_macro_recall,

            "f1_gap":
                train_metrics["f1_score"]
                - val_metrics["f1_score"],

            "training_time_seconds":
                training_time,

            "total_nodes":
                total_nodes,

            "model_size_mib":
                model_path.stat().st_size
                / (1024 ** 2),

            "model_file":
                model_path.name
        }

        results.append(record)

        for attack, count in (

            training_data["Attack_Type"]

            .value_counts()

            .items()
        ):

            training_distributions.append({

                "model": model_name,

                "strategy": strategy_name,

                "attack_type": attack,

                "count": count
            })

        print(
            f"Training records: "
            f"{len(training_data):,}"
        )

        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy']:.6f}"
        )

        print(
            f"Validation precision: "
            f"{val_metrics['precision']:.6f}"
        )

        print(
            f"Validation recall: "
            f"{val_metrics['recall']:.6f}"
        )

        print(
            f"Validation F1: "
            f"{val_metrics['f1_score']:.6f}"
        )

        print(
            f"False positive rate: "
            f"{val_metrics['false_positive_rate']:.6f}"
        )

        print(
            f"Macro attack recall: "
            f"{macro_attack_recall:.6f}"
        )

        print(
            f"Macro recall (support >= 30): "
            f"{supported_macro_recall:.6f}"
        )

        print(
            f"Training time: "
            f"{training_time:.4f} seconds"
        )


# Save experimental results

results_df = pd.DataFrame(results)

attack_df = pd.DataFrame(
    attack_results
)

results_df.to_csv(

    TABLE_DIR /
    "class_imbalance_results.csv",

    index=False
)

attack_df.to_csv(

    TABLE_DIR /
    "class_imbalance_attack_results.csv",

    index=False
)

pd.DataFrame(
    training_distributions
).to_csv(

    TABLE_DIR /
    "imbalance_training_distributions.csv",

    index=False
)

summary_columns = [

    "model",

    "strategy",

    "validation_accuracy",

    "validation_precision",

    "validation_recall",

    "validation_f1_score",

    "validation_false_positive_rate",

    "macro_attack_recall",

    "macro_attack_recall_support30"
]

print("\nCLASS IMBALANCE COMPARISON")

print(

    results_df[summary_columns]

    .to_string(index=False)
)


# Compare overall performance

for metric, title, filename in [

    (
        "validation_f1_score",

        "F1-score",

        "29_imbalance_f1_comparison.png"
    ),

    (
        "validation_recall",

        "Overall Attack Recall",

        "30_imbalance_recall_comparison.png"
    ),

    (
        "validation_false_positive_rate",

        "False Positive Rate",

        "31_imbalance_fpr_comparison.png"
    ),

    (
        "macro_attack_recall",

        "Macro Attack Recall",

        "32_imbalance_macro_recall.png"
    ),

    (
        "macro_attack_recall_support30",

        "Macro Recall: Attacks with Support >= 30",

        "33_imbalance_supported_macro_recall.png"
    )
]:

    pivot = results_df.pivot(

        index="strategy",

        columns="model",

        values=metric
    ).reindex(
        list(strategies.keys())
    )

    ax = (
        pivot * 100
    ).plot(

        kind="bar",

        figsize=(11, 6),

        rot=15,

        color=[
            "steelblue",
            "seagreen"
        ]
    )

    ax.set_title(title)

    ax.set_ylabel(
        "Percentage (%)"
    )

    ax.set_xlabel("")

    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.4f",

            fontsize=8,

            padding=3
        )

    ax.margins(y=0.15)

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()


# Attack-specific recall heatmaps

for model_name in models:

    model_results = attack_df[

        attack_df["model"] == model_name
    ]

    recall_matrix = (

        model_results.pivot(

            index="attack_type",

            columns="strategy",

            values="recall"

        ).reindex(
            columns=list(strategies.keys())
        )
    )

    support = (

        model_results.groupby(
            "attack_type"
        )["support"].first()
    )

    recall_matrix.index = [

        f"{attack} (n={support[attack]})"

        for attack in recall_matrix.index
    ]

    fig, ax = plt.subplots(

        figsize=(12, 9)
    )

    sns.heatmap(

        recall_matrix * 100,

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

        f"Attack-specific Recall: {model_name}"
    )

    ax.set_xlabel(
        "Imbalance treatment"
    )

    ax.set_ylabel(
        "Attack category"
    )

    safe_model = (

        model_name.lower()

        .replace(" ", "_")
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        f"imbalance_{safe_model}_attack_heatmap.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 15. Individual Bot attack comparison
# ==========================================

bot_results = attack_df[

    attack_df["attack_type"] == "Bot"
]

if not bot_results.empty:

    print("\nBOT ATTACK DETECTION")

    print(

        bot_results[[
            "model",
            "strategy",
            "support",
            "detected",
            "missed",
            "recall"
        ]].to_string(index=False)
    )

    bot_pivot = bot_results.pivot(

        index="strategy",

        columns="model",

        values="recall"
    ).reindex(
        list(strategies.keys())
    )

    ax = (
        bot_pivot * 100
    ).plot(

        kind="bar",

        figsize=(11, 6),

        rot=15
    )

    ax.set_title(
        "Effect of Class Imbalance on Bot Detection"
    )

    ax.set_ylabel(
        "Bot detection recall (%)"
    )

    ax.set_xlabel("")

    ax.set_ylim(0, 115)

    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.2f",

            padding=3
        )

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR /
        "34_imbalance_bot_recall.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()


# Recall versus false alarm trade-off

fig, ax = plt.subplots(
    figsize=(10, 7)
)

markers = {

    "Unweighted": "o",

    "Binary Balanced": "s",

    "Undersampling 2:1": "^",

    "Attack Subtype Weighted": "D"
}

colors = {

    "Decision Tree": "steelblue",

    "Random Forest": "seagreen"
}

for _, row in results_df.iterrows():

    ax.scatter(

        row[
            "validation_false_positive_rate"
        ] * 100,

        row[
            "macro_attack_recall"
        ] * 100,

        color=colors[row["model"]],

        marker=markers[row["strategy"]],

        s=100,

        label=(
            row["model"]
            + " - "
            + row["strategy"]
        )
    )

ax.set_xlabel(
    "False Positive Rate (%)"
)

ax.set_ylabel(
    "Macro Attack Recall (%)"
)

ax.set_title(

    "Rare Attack Detection versus False Alarms"
)

ax.legend(
    fontsize=8,
    loc="best"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /
    "35_imbalance_recall_fpr_tradeoff.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# Computational cost comparison

time_pivot = results_df.pivot(

    index="strategy",

    columns="model",

    values="training_time_seconds"

).reindex(
    list(strategies.keys())
)

ax = time_pivot.plot(

    kind="bar",

    figsize=(10, 6),

    rot=15
)

ax.set_ylabel("Training time (seconds)")

ax.set_xlabel("")

ax.set_title(

    "Computational Cost of Imbalance Treatments"
)

for container in ax.containers:

    ax.bar_label(

        container,

        fmt="%.2f",

        padding=3
    )

ax.margins(y=0.15)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR /
    "36_imbalance_training_time.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# Measure improvement over unweighted

reference = results_df[

    results_df["strategy"] == "Unweighted"
][[

    "model",

    "validation_f1_score",

    "validation_false_positive_rate",

    "macro_attack_recall"
]].rename(columns={

    "validation_f1_score":
        "reference_f1",

    "validation_false_positive_rate":
        "reference_fpr",

    "macro_attack_recall":
        "reference_macro_recall"
})

improvement = results_df.merge(

    reference,

    on="model",

    how="left"
)

improvement["f1_change_pp"] = (

    improvement["validation_f1_score"]

    - improvement["reference_f1"]

) * 100

improvement["fpr_change_pp"] = (

    improvement["validation_false_positive_rate"]

    - improvement["reference_fpr"]

) * 100

improvement["macro_recall_change_pp"] = (

    improvement["macro_attack_recall"]

    - improvement["reference_macro_recall"]

) * 100

improvement.to_csv(

    TABLE_DIR /
    "class_imbalance_improvement.csv",

    index=False
)

print("\nIMPROVEMENT OVER UNWEIGHTED MODEL")

print(

    improvement[[

        "model",

        "strategy",

        "f1_change_pp",

        "fpr_change_pp",

        "macro_recall_change_pp"

    ]].to_string(index=False)
)


# Save experimental configuration

configuration = {

    "random_state": RANDOM_STATE,

    "undersampling_ratio":
        UNDERSAMPLING_RATIO,

    "weight_exponent":
        WEIGHT_EXPONENT,

    "minimum_raw_weight":
        MIN_WEIGHT,

    "maximum_raw_weight":
        MAX_WEIGHT,

    "binary_weights":
        binary_weight_dict,

    "training_validation_overlap":
        overlap,

    "strategies":
        list(strategies.keys()),

    "test_evaluated":
        False
}

with open(

    TABLE_DIR /
    "imbalance_experiment_configuration.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        configuration,

        file,

        indent=4
    )


# Completion summary
print("CLASS IMBALANCE EXPERIMENT COMPLETED")

print(f"\nModels evaluated: {len(results_df)}")

print(f"Models saved to: {MODEL_DIR}")

print(f"Results saved to: {TABLE_DIR}")

print(f"Figures saved to: {FIGURE_DIR}")

print(
    "\nThe reserved test dataset "
    "was not evaluated."
)
