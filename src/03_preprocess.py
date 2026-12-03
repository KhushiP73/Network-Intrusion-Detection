from pathlib import Path
import re
import json

import numpy as np
import pandas as pd

# Project configuration

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "results" / "tables"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

TRAIN_SAMPLE_TARGET = 210000
MIN_RARE_TRAIN_RECORDS = 30

# Set to None to use the full training partition
# TRAIN_SAMPLE_TARGET = None

print("CIC-IDS2017 DATA PREPROCESSING")

# Define identifier columns

IDENTIFIER_COLUMNS = {
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "timestamp"
}

# Define label standardization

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
    # Remove inconsistent separators and encoding artifacts
    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(value).lower()
    )


LABEL_LOOKUP = {
    label_key(label): label
    for label in EXPECTED_LABELS
}

# Common spelling variant
LABEL_LOOKUP["infilteration"] = "Infiltration"


def standardize_labels(series):

    keys = series.map(
        lambda x: label_key(x)
        if pd.notna(x) else ""
    )

    # Correct inconsistent web-attack separators
    for suffix, canonical in [
        ("bruteforce", "Web Attack - Brute Force"),
        ("xss", "Web Attack - XSS"),
        ("sqlinjection", "Web Attack - Sql Injection")
    ]:
        mask = (
            keys.str.startswith("webattack")
            & keys.str.endswith(suffix)
        )

        keys.loc[mask] = label_key(canonical)

    return keys.map(LABEL_LOOKUP)

# Locate dataset files

csv_files = sorted(RAW_DIR.rglob("*.csv"))

if len(csv_files) != 8:
    raise ValueError(
        f"Expected 8 CSV files, found {len(csv_files)}."
    )

print(f"\nCSV files found: {len(csv_files)}")

# Load and clean individual files

dataframes = []
cleaning_log = []
reference_features = None

for file in csv_files:

    print(f"\nProcessing: {file.name}")

    df = pd.read_csv(
        file,
        encoding="latin-1",
        low_memory=False
    )

    df.columns = df.columns.str.strip()

    if df.columns.duplicated().any():
        raise ValueError(
            f"Duplicate column names in {file.name}"
        )

    initial_rows = len(df)

    if "Label" not in df.columns:
        raise ValueError(
            f"Label column not found in {file.name}"
        )

    # Standardize original attack categories
    original_labels = (
        df["Label"]
        .astype("string")
        .str.strip()
    )

    standardized = standardize_labels(
        original_labels
    )

    unknown_mask = (
        standardized.isna()
        & original_labels.notna()
        & original_labels.ne("")
    )

    if unknown_mask.any():
        unknown = (
            original_labels[unknown_mask]
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Unrecognized attack labels: {unknown}"
        )

    df["Attack_Type"] = standardized

    missing_label_rows = int(
        df["Attack_Type"].isna().sum()
    )

    df = df.dropna(
        subset=["Attack_Type"]
    ).copy()

    # Remove direct identifiers and original label
    removed_columns = [
        column for column in df.columns
        if column.lower() in IDENTIFIER_COLUMNS
    ]

    df = df.drop(
        columns=removed_columns + ["Label"]
    )

    feature_columns = [
        column for column in df.columns
        if column != "Attack_Type"
    ]

    # Verify feature consistency across all files
    if reference_features is None:

        reference_features = feature_columns.copy()

    elif set(feature_columns) != set(reference_features):

        raise ValueError(
            f"Inconsistent features in {file.name}"
        )

    feature_columns = reference_features

    df = df[
        feature_columns + ["Attack_Type"]
    ]

    # Convert all input features to numerical values
    for column in feature_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).astype("float32")

    # Identify infinite values
    infinite_rows = int(
        np.isinf(
            df[feature_columns].to_numpy()
        ).any(axis=1).sum()
    )

    # Convert infinity to missing values
    df[feature_columns] = df[
        feature_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove records with invalid input features
    invalid_rows = int(
        df[feature_columns]
        .isna()
        .any(axis=1)
        .sum()
    )

    df = df.dropna(
        subset=feature_columns
    ).copy()

    # Standardize negative zero
    for column in feature_columns:
        df[column] = df[column] + 0.0

    # Retain provenance for future robustness analysis
    # This column must never be used as a model feature
    df["Source_File"] = file.name

    # Convert original labels to binary classification
    df["Target"] = (
        df["Attack_Type"] != "BENIGN"
    ).astype("int8")

    # Hash only input features, not labels or metadata
    df["Feature_Hash"] = pd.util.hash_pandas_object(
        df[feature_columns],
        index=False
    )

    cleaning_log.append({
        "file": file.name,
        "original_rows": initial_rows,
        "missing_label_rows": missing_label_rows,
        "infinite_rows": infinite_rows,
        "invalid_feature_rows": invalid_rows,
        "valid_rows": len(df),
        "removed_identifiers": ", ".join(
            removed_columns
        )
    })

    print(f"Original records: {initial_rows:,}")
    print(f"Invalid feature rows: {invalid_rows:,}")
    print(f"Valid records: {len(df):,}")

    dataframes.append(df)

    del df

# Combine all valid observations

combined = pd.concat(
    dataframes,
    ignore_index=True
)

del dataframes

rows_before_deduplication = len(combined)

pd.DataFrame(cleaning_log).to_csv(
    TABLE_DIR / "preprocessing_file_log.csv",
    index=False
)

print(
    f"\nCombined valid records: "
    f"{len(combined):,}"
)

print(
    f"Candidate features: "
    f"{len(reference_features)}"
)

#  Identify conflicting labels

label_variation = (
    combined.groupby("Feature_Hash")[
        "Attack_Type"
    ].nunique()
)

conflicting_hashes = label_variation[
    label_variation > 1
].index

conflict_mask = combined[
    "Feature_Hash"
].isin(conflicting_hashes)

conflicting_rows = int(conflict_mask.sum())

conflict_summary = (
    combined.loc[conflict_mask, "Attack_Type"]
    .value_counts()
    .rename_axis("attack_type")
    .reset_index(name="removed_records")
)

conflict_summary.to_csv(
    TABLE_DIR / "conflicting_label_records.csv",
    index=False
)

combined = combined.loc[
    ~conflict_mask
].copy()

print(
    f"\nConflicting-label rows removed: "
    f"{conflicting_rows:,}"
)

# Remove duplicate feature records

rows_before_duplicates = len(combined)

combined = combined.drop_duplicates(
    subset=["Feature_Hash"],
    keep="first"
).reset_index(drop=True)

duplicates_removed = (
    rows_before_duplicates - len(combined)
)

print(
    f"Duplicate feature records removed: "
    f"{duplicates_removed:,}"
)

print(
    f"Unique cleaned records: "
    f"{len(combined):,}"
)

# Record the cleaned attack distribution
cleaned_counts = (
    combined["Attack_Type"]
    .value_counts()
    .rename_axis("attack_type")
    .reset_index(name="count")
)

cleaned_counts.to_csv(
    TABLE_DIR / "cleaned_class_distribution.csv",
    index=False
)

# Rare-class-aware stratified splitting

rng = np.random.default_rng(RANDOM_STATE)

train_indices = []
validation_indices = []
test_indices = []
split_notes = []

for attack_type, group in combined.groupby(
    "Attack_Type",
    sort=True
):

    indices = rng.permutation(
        group.index.to_numpy()
    )

    n = len(indices)

    if n < 3:

        train_indices.extend(indices)

        split_notes.append({
            "attack_type": attack_type,
            "count": n,
            "note": "Training only: fewer than 3 records"
        })

        continue

    n_validation = max(
        1, round(n * VALIDATION_FRACTION)
    )

    n_test = max(
        1, round(n * TEST_FRACTION)
    )

    n_train = n - n_validation - n_test

    train_indices.extend(
        indices[:n_train]
    )

    validation_indices.extend(
        indices[n_train:n_train + n_validation]
    )

    test_indices.extend(
        indices[n_train + n_validation:]
    )


train_pool = combined.loc[
    train_indices
].copy()

validation_df = combined.loc[
    validation_indices
].copy()

test_df = combined.loc[
    test_indices
].copy()

del combined

print("\nFull partition sizes:")

print(f"Training pool: {len(train_pool):,}")
print(f"Validation: {len(validation_df):,}")
print(f"Testing: {len(test_df):,}")

pd.DataFrame(
    split_notes,
    columns=["attack_type", "count", "note"]
).to_csv(
    TABLE_DIR / "rare_class_split_notes.csv",
    index=False
)

# Sample the training partition only

if (
    TRAIN_SAMPLE_TARGET is not None
    and len(train_pool) > TRAIN_SAMPLE_TARGET
):

    sampling_fraction = (
        TRAIN_SAMPLE_TARGET / len(train_pool)
    )

    sampled_groups = []

    for attack_type, group in train_pool.groupby(
        "Attack_Type",
        sort=True
    ):

        proportional_count = round(
            len(group) * sampling_fraction
        )

        sample_count = min(
            len(group),
            max(
                MIN_RARE_TRAIN_RECORDS,
                proportional_count
            )
        )

        sampled_groups.append(
            group.sample(
                n=sample_count,
                random_state=RANDOM_STATE
            )
        )

    train_df = pd.concat(
        sampled_groups,
        ignore_index=True
    )

    del sampled_groups

else:

    train_df = train_pool.copy()

del train_pool

print(
    f"\nSelected training records: "
    f"{len(train_df):,}"
)

# Shuffle all partitions reproducibly

train_df = train_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

validation_df = validation_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

test_df = test_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# Remove constant features
# Based exclusively on training data

constant_features = train_df[
    reference_features
].columns[
    train_df[reference_features].nunique() <= 1
].tolist()

selected_features = [
    feature for feature in reference_features
    if feature not in constant_features
]

for dataset in [
    train_df,
    validation_df,
    test_df
]:

    dataset.drop(
        columns=constant_features,
        inplace=True
    )

print(
    f"\nConstant features removed: "
    f"{len(constant_features)}"
)

print(
    f"Remaining input features: "
    f"{len(selected_features)}"
)

pd.DataFrame({
    "constant_feature": constant_features
}).to_csv(
    TABLE_DIR / "training_constant_features.csv",
    index=False
)

# Audit partition leakage

def feature_hashes(dataset):

    return set(
        pd.util.hash_pandas_object(
            dataset[selected_features].astype("float32"),
            index=False
        ).tolist()
    )

# Removing constant features can cause previously
# different observations to become identical.
# Remove any resulting overlap from evaluation sets.

train_hashes = feature_hashes(train_df)

validation_hash_series = (
    pd.util.hash_pandas_object(
        validation_df[selected_features].astype("float32"),
        index=False
    )
)

validation_overlap = validation_hash_series.isin(
    train_hashes
)

validation_overlap_removed = int(
    validation_overlap.sum()
)

validation_df = validation_df.loc[
    ~validation_overlap
].reset_index(drop=True)

validation_hashes = feature_hashes(
    validation_df
)

test_hash_series = pd.util.hash_pandas_object(
    test_df[selected_features].astype("float32"),
    index=False
)

test_overlap = test_hash_series.isin(
    train_hashes | validation_hashes
)

test_overlap_removed = int(test_overlap.sum())

test_df = test_df.loc[
    ~test_overlap
].reset_index(drop=True)

test_hashes = feature_hashes(test_df)

assert not train_hashes & validation_hashes
assert not train_hashes & test_hashes
assert not validation_hashes & test_hashes

print("\nPartition leakage audit: PASSED")

# Confirm both classes exist in each partition
for name, dataset in [
    ("Train", train_df),
    ("Validation", validation_df),
    ("Test", test_df)
]:

    if set(dataset["Target"].unique()) != {0, 1}:
        raise ValueError(
            f"{name} does not contain both classes."
        )

    if not np.isfinite(
        dataset[selected_features].to_numpy()
    ).all():
        raise ValueError(
            f"{name} contains invalid values."
        )

    assert (
        dataset["Target"]
        == (dataset["Attack_Type"] != "BENIGN")
    ).all()

forbidden_features = {
    "Label",
    "Attack_Type",
    "Target",
    "Source_File",
    "Feature_Hash"
}

assert not (
    set(selected_features) & forbidden_features
)

assert selected_features

# Save processed datasets

datasets = {
    "train": train_df,
    "validation": validation_df,
    "test": test_df
}

for name, dataset in datasets.items():

    output_columns = selected_features + [
        "Attack_Type",
        "Source_File",
        "Target"
    ]

    dataset[output_columns].to_parquet(
        PROCESSED_DIR / f"{name}.parquet",
        index=False
    )

    print(
        f"Saved {name}.parquet: "
        f"{len(dataset):,} records"
    )


# ==========================================
# 15. Save the approved feature list
# ==========================================

with open(
    PROCESSED_DIR / "feature_columns.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        selected_features,
        file,
        indent=4
    )

# Generate split distribution tables

split_counts = {}

for name, dataset in datasets.items():

    split_counts[name] = (
        dataset["Attack_Type"].value_counts()
    )

distribution = pd.DataFrame(
    split_counts
).fillna(0).astype(int)

distribution["total"] = (
    distribution.sum(axis=1)
)

distribution.index.name = "attack_type"

distribution.to_csv(
    TABLE_DIR / "split_attack_distribution.csv"
)

binary_summary = []

for name, dataset in datasets.items():

    benign_count = int(
        (dataset["Target"] == 0).sum()
    )

    malicious_count = int(
        (dataset["Target"] == 1).sum()
    )

    binary_summary.append({
        "partition": name,
        "total_records": len(dataset),
        "benign_records": benign_count,
        "malicious_records": malicious_count,
        "malicious_percentage":
            malicious_count / len(dataset) * 100
    })

pd.DataFrame(binary_summary).to_csv(
    TABLE_DIR / "split_binary_distribution.csv",
    index=False
)

# Save preprocessing audit report

audit = {
    "random_state": RANDOM_STATE,
    "training_sample_target": TRAIN_SAMPLE_TARGET,
    "original_records": sum(
        row["original_rows"]
        for row in cleaning_log
    ),
    "valid_records_before_deduplication":
        rows_before_deduplication,
    "conflicting_records_removed":
        conflicting_rows,
    "duplicate_records_removed":
        duplicates_removed,
    "original_feature_count":
        len(reference_features),
    "constant_features_removed":
        len(constant_features),
    "final_feature_count":
        len(selected_features),
    "validation_overlap_removed":
        validation_overlap_removed,
    "test_overlap_removed":
        test_overlap_removed,
    "training_records": len(train_df),
    "validation_records": len(validation_df),
    "test_records": len(test_df),
    "feature_hash_overlap": {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0
    }
}

with open(
    TABLE_DIR / "preprocessing_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        audit,
        file,
        indent=4
    )

print("\nFinal attack distribution:")

print(distribution.to_string())

print("\nFinal partition summary:")

print(
    pd.DataFrame(binary_summary)
    .to_string(index=False)
)

print("PREPROCESSING COMPLETED SUCCESSFULLY")

print(f"\nProcessed datasets: {PROCESSED_DIR}")
print(f"Audit reports: {TABLE_DIR}")
