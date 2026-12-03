from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

with open(
    DATA_DIR / "feature_columns.json",
    encoding="utf-8"
) as file:

    features = json.load(file)

validation_df = pd.read_parquet(
    DATA_DIR / "validation.parquet",
    columns=features + ["Target"]
)

sample = validation_df.sample(
    n=min(10, len(validation_df)),
    random_state=42
)

X_sample = sample[features]

for filename in [
    "dummy_classifier_baseline.joblib",
    "decision_tree_baseline.joblib",
    "random_forest_baseline.joblib"
]:

    model = joblib.load(
        MODEL_DIR / filename
    )

    assert model.n_features_in_ == len(features)

    if hasattr(model, "feature_names_in_"):
        assert list(
            model.feature_names_in_
        ) == features

    predictions = model.predict(X_sample)

    probabilities = model.predict_proba(
        X_sample
    )

    positive_index = list(
        model.classes_
    ).index(1)

    assert set(predictions).issubset({0, 1})

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )

    output = pd.DataFrame({
        "actual": sample["Target"].to_numpy(),

        "predicted": predictions,

        "attack_probability":
            probabilities[:, positive_index]
    })

    print(f"\nMODEL: {filename}")
    print(output.to_string(index=False))

print("\nAll saved model checks passed.")
