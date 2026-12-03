from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

with open(
    DATA_DIR / "feature_columns.json",
    encoding="utf-8"
) as file:

    features = json.load(file)

assert features
assert len(features) == len(set(features))

forbidden = {
    "Label",
    "Target",
    "Attack_Type",
    "Source_File",
    "Feature_Hash"
}

assert not (set(features) & forbidden)

hash_sets = {}

for name in ["train", "validation", "test"]:

    df = pd.read_parquet(
        DATA_DIR / f"{name}.parquet"
    )

    X = df[features].astype("float32")
    y = df["Target"]

    print("\n" + "=" * 50)
    print(name.upper())
    print("=" * 50)

    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)

    print("Missing values:", X.isna().sum().sum())

    print("\nBinary class distribution:")
    print(y.value_counts())

    print("\nAttack category distribution:")
    print(df["Attack_Type"].value_counts())

    assert set(y.unique()) == {0, 1}

    assert (
        y == (df["Attack_Type"] != "BENIGN")
    ).all()

    assert np.isfinite(
        X.to_numpy()
    ).all()

    hash_sets[name] = set(
        pd.util.hash_pandas_object(
            X,
            index=False
        ).tolist()
    )

    del df, X, y


assert not (
    hash_sets["train"]
    & hash_sets["validation"]
)

assert not (
    hash_sets["train"]
    & hash_sets["test"]
)

assert not (
    hash_sets["validation"]
    & hash_sets["test"]
)

print("\nAll dataset verification checks passed.")
print("No exact feature-hash overlap detected.")
print("Dataset is ready for model training.")
