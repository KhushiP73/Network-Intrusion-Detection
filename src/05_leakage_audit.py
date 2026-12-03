from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "results" / "tables"
MODEL_DIR = ROOT / "models"

TABLE_DIR.mkdir(parents=True, exist_ok=True)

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

X_train = train[features]
y_train = train["Target"]

X_val = validation[features]
y_val = validation["Target"]

print("EXPERIMENT: LEAKAGE AUDIT")

# Check forbidden features

forbidden = {
    "target",
    "label",
    "attack_type",
    "source_file",
    "feature_hash",
    "flow id",
    "source ip",
    "destination ip",
    "src ip",
    "dst ip",
    "timestamp"
}

unexpected = [
    f for f in features
    if f.strip().lower() in forbidden
]

if unexpected:
    raise ValueError(
        f"Potential leakage features: {unexpected}"
    )

print("\nForbidden feature check: PASSED")

print("\nApproved input features:")

for i, feature in enumerate(features, 1):
    print(f"{i:02d}. {feature}")

# Check duplicate overlap

train_hashes = pd.util.hash_pandas_object(
    X_train.astype("float32"),
    index=False
)

val_hashes = pd.util.hash_pandas_object(
    X_val.astype("float32"),
    index=False
)

overlap = int(
    val_hashes.isin(train_hashes).sum()
)

print(f"\nValidation records overlapping training: {overlap}")

if overlap:
    print(
        "WARNING: Exact overlap exists in the "
        "float32 model-input representation."
    )
else:
    print("Exact overlap check: PASSED")

# Single-feature predictive performance

results = []

for feature in features:

    model = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=20,
        random_state=RANDOM_STATE
    )

    model.fit(
        X_train[[feature]],
        y_train
    )

    predictions = model.predict(
        X_val[[feature]]
    )

    probabilities = model.predict_proba(
        X_val[[feature]]
    )[:, 1]

    result = {
        "feature": feature,

        "accuracy": accuracy_score(
            y_val,
            predictions
        ),

        "recall": recall_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_val,
            probabilities
        )
    }

    results.append(result)

audit = pd.DataFrame(results)

audit = audit.sort_values(
    "f1_score",
    ascending=False
)

audit.to_csv(
    TABLE_DIR / "single_feature_audit.csv",
    index=False
)

print("\nTOP 15 INDIVIDUAL FEATURES")

print(
    audit.head(15).to_string(index=False)
)

# Inspect baseline attack-specific recall

attack_results = []

for name, filename in [
    (
        "Decision Tree",
        "decision_tree_baseline.joblib"
    ),
    (
        "Random Forest",
        "random_forest_baseline.joblib"
    )
]:

    model = joblib.load(
        MODEL_DIR / filename
    )

    predictions = model.predict(X_val)

    evaluation = pd.DataFrame({
        "attack_type":
            validation["Attack_Type"],

        "actual": y_val,

        "predicted": predictions
    })

    malicious = evaluation[
        evaluation["actual"] == 1
    ]

    for attack, group in malicious.groupby(
        "attack_type"
    ):

        total = len(group)

        detected = int(
            group["predicted"].sum()
        )

        attack_results.append({
            "model": name,
            "attack_type": attack,
            "support": total,
            "detected": detected,
            "missed": total - detected,
            "recall": detected / total
        })

attack_df = pd.DataFrame(attack_results)

attack_df.to_csv(
    TABLE_DIR / "baseline_attack_audit.csv",
    index=False
)

print("\nATTACK-SPECIFIC DETECTION")

print(
    attack_df.to_string(index=False)
)

print("\nLEAKAGE AUDIT COMPLETED")

print(
    "The test dataset remains unused."
)