from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "results" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(DATA_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}"
    )

print("CIC-IDS2017 DATASET INSPECTION")

print(f"CSV files found: {len(csv_files)}")

if len(csv_files) != 8:
    print("WARNING: Expected eight CSV files.")

# Initialize inspection variables

file_summary = []
label_counts = Counter()
reference_columns = None
total_rows = 0

# Inspect each CSV file

for file in csv_files:

    print(f"\nInspecting: {file.name}")

    df = pd.read_csv(
        file,
        encoding="latin-1",
        low_memory=False
    )

    # Remove whitespace from column names
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        raise ValueError(
            f"Label column missing in {file.name}"
        )

    # Dataset dimensions
    rows, columns = df.shape
    total_rows += rows

    # Check schema consistency
    if reference_columns is None:
        reference_columns = df.columns.tolist()

    same_schema = (
        df.columns.tolist() == reference_columns
    )

    # Clean whitespace from labels
    labels = df["Label"].astype("string").str.strip()

    counts = labels.fillna(
        "<MISSING>"
    ).value_counts()

    label_counts.update(counts.to_dict())

    # Missing values
    missing_cells = int(
        df.isna().sum().sum()
    )

    missing_rows = int(
        df.isna().any(axis=1).sum()
    )

    # Infinite numerical values
    numeric_df = df.select_dtypes(
        include=[np.number]
    )

    infinite_mask = np.isinf(
        numeric_df.to_numpy()
    )

    infinite_cells = int(
        infinite_mask.sum()
    )

    infinite_rows = int(
        infinite_mask.any(axis=1).sum()
    )

    # Exact duplicate records within this file
    duplicate_rows = int(
        df.duplicated().sum()
    )

    # Save inspection summary
    file_summary.append({
        "file": file.name,
        "rows": rows,
        "columns": columns,
        "same_schema": same_schema,
        "missing_cells": missing_cells,
        "missing_rows": missing_rows,
        "infinite_cells": infinite_cells,
        "infinite_rows": infinite_rows,
        "duplicate_rows": duplicate_rows
    })

    print(f"Rows: {rows:,}")
    print(f"Columns: {columns}")
    print(f"Missing values: {missing_cells:,}")
    print(f"Infinite values: {infinite_cells:,}")
    print(f"Duplicate rows: {duplicate_rows:,}")
    print(f"Consistent schema: {same_schema}")

    print("\nClass distribution:")
    print(counts.to_string())

    del df, numeric_df, infinite_mask


# Create dataset summary

summary_df = pd.DataFrame(file_summary)

labels_df = pd.DataFrame(
    label_counts.items(),
    columns=["attack_type", "count"]
)

labels_df = labels_df.sort_values(
    "count",
    ascending=False
).reset_index(drop=True)

labels_df["percentage"] = (
    labels_df["count"] / total_rows * 100
)

# Export results

summary_df.to_csv(
    OUTPUT_DIR / "raw_file_summary.csv",
    index=False
)

labels_df.to_csv(
    OUTPUT_DIR / "raw_class_distribution.csv",
    index=False
)

pd.DataFrame({
    "column_name": reference_columns
}).to_csv(
    OUTPUT_DIR / "feature_names.csv",
    index=False
)

# Display final results

print("COMPLETE DATASET SUMMARY")

print(f"Total files: {len(csv_files)}")
print(f"Total records: {total_rows:,}")
print(f"Observed labels: {len(labels_df)}")

print("\nCombined class distribution:")
print(labels_df.to_string(index=False))

print("\nInspection reports saved in:")
print(OUTPUT_DIR)

print("\nDataset inspection completed successfully.")
