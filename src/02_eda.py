from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project configuration

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EDA_SAMPLE_PER_FILE = 15000

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12
})

print("EXPLORATORY DATA ANALYSIS")

# Load initial inspection reports

file_summary = pd.read_csv(
    TABLE_DIR / "raw_file_summary.csv"
)

class_distribution = pd.read_csv(
    TABLE_DIR / "raw_class_distribution.csv"
)

class_distribution = class_distribution[
    class_distribution["attack_type"] != "<MISSING>"
].copy()

print("\nOriginal class distribution:")
print(class_distribution.to_string(index=False))

# Binary class distribution

class_distribution["binary_class"] = np.where(
    class_distribution["attack_type"]
    .str.strip().str.upper() == "BENIGN",
    "Benign",
    "Malicious"
)

binary_counts = (
    class_distribution
    .groupby("binary_class")["count"]
    .sum()
)

binary_summary = binary_counts.reset_index()

binary_summary["percentage"] = (
    binary_summary["count"]
    / binary_summary["count"].sum()
    * 100
)

binary_summary.to_csv(
    TABLE_DIR / "binary_class_distribution.csv",
    index=False
)

print("\nBinary class distribution:")
print(binary_summary.to_string(index=False))

imbalance_ratio = (
    binary_counts.max() / binary_counts.min()
)

print(f"\nImbalance ratio: {imbalance_ratio:.2f}:1")

fig, ax = plt.subplots(figsize=(7, 5))

ax.pie(
    binary_counts.values,
    labels=binary_counts.index,
    autopct="%1.2f%%",
    startangle=90,
    colors=["steelblue", "coral"],
    wedgeprops={"width": 0.45}
)

ax.set_title("Binary Class Distribution")

fig.savefig(
    FIGURE_DIR / "01_binary_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Individual attack distribution

attacks = class_distribution[
    class_distribution["binary_class"] == "Malicious"
].sort_values("count", ascending=True)

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    attacks["attack_type"],
    attacks["count"],
    color="steelblue"
)

ax.set_xscale("log")
ax.set_xlabel("Number of observations (log scale)")
ax.set_ylabel("Attack category")
ax.set_title("Distribution of Individual Attack Types")

for i, count in enumerate(attacks["count"]):
    ax.text(
        count * 1.08,
        i,
        f"{count:,}",
        va="center",
        fontsize=9
    )

ax.set_xlim(
    max(1, attacks["count"].min() / 2),
    attacks["count"].max() * 3
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "02_attack_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

attacks.to_csv(
    TABLE_DIR / "attack_type_distribution.csv",
    index=False
)

# Dataset quality assessment

quality_columns = [
    "missing_rows",
    "infinite_rows",
    "duplicate_rows"
]

quality_summary = pd.DataFrame({
    "issue": quality_columns,
    "count": [
        file_summary[column].sum()
        for column in quality_columns
    ]
})

quality_summary["percentage"] = (
    quality_summary["count"]
    / file_summary["rows"].sum()
    * 100
)

quality_summary.to_csv(
    TABLE_DIR / "data_quality_summary.csv",
    index=False
)

print("\nDataset quality summary:")
print(quality_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    ["Missing", "Infinite", "Duplicate"],
    quality_summary["count"],
    color=["steelblue", "darkorange", "indianred"]
)

ax.set_ylabel("Number of affected records")
ax.set_title("Raw Dataset Quality Issues")

for i, count in enumerate(quality_summary["count"]):
    ax.annotate(
        f"{count:,}",
        (i, count),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center"
    )

ax.set_ylim(
    0,
    max(1, quality_summary["count"].max() * 1.15)
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "03_data_quality.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Load a manageable EDA sample

csv_files = sorted(DATA_DIR.rglob("*.csv"))

sample_list = []

for file in csv_files:

    print(f"\nSampling: {file.name}")

    df = pd.read_csv(
        file,
        encoding="latin-1",
        low_memory=False
    )

    df.columns = df.columns.str.strip()

    sample = df.sample(
        n=min(EDA_SAMPLE_PER_FILE, len(df)),
        random_state=RANDOM_STATE
    )

    sample_list.append(sample)

    del df

if not sample_list:
    raise FileNotFoundError("No raw CSV files found.")

eda_df = pd.concat(
    sample_list,
    ignore_index=True
)

del sample_list

print(f"\nEDA sample size: {len(eda_df):,}")

# Prepare temporary EDA data

eda_df["Label"] = (
    eda_df["Label"]
    .astype("string")
    .str.strip()
)

eda_df = eda_df.dropna(
    subset=["Label"]
).copy()

eda_df = eda_df[
    eda_df["Label"] != ""
].copy()

eda_df["Traffic_Type"] = np.where(
    eda_df["Label"].str.upper() == "BENIGN",
    "Benign",
    "Malicious"
)

eda_df = eda_df.replace(
    [np.inf, -np.inf],
    np.nan
)

numeric_df = eda_df.select_dtypes(
    include=[np.number]
).copy()

identifier_columns = {
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "timestamp"
}

numeric_df = numeric_df.drop(
    columns=[
        c for c in numeric_df.columns
        if c.lower() in identifier_columns
    ],
    errors="ignore"
)

# Descriptive statistics

statistics = numeric_df.describe().T

statistics["missing_count"] = (
    numeric_df.isna().sum()
)

statistics["missing_percentage"] = (
    numeric_df.isna().mean() * 100
)

statistics["unique_values"] = (
    numeric_df.nunique()
)

statistics.to_csv(
    TABLE_DIR / "feature_statistics.csv"
)

constant_features = numeric_df.columns[
    numeric_df.nunique() <= 1
].tolist()

print("\nConstant features in EDA sample:")
print(constant_features)

pd.DataFrame({
    "constant_feature": constant_features
}).to_csv(
    TABLE_DIR / "constant_features.csv",
    index=False
)

# Feature correlation analysis

correlation_data = numeric_df.drop(
    columns=constant_features
)

correlation_matrix = correlation_data.corr(
    method="pearson"
)

correlation_matrix.to_csv(
    TABLE_DIR / "feature_correlation_matrix.csv"
)

fig, ax = plt.subplots(figsize=(20, 17))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
    xticklabels=True,
    yticklabels=True
)

ax.set_title("Network Feature Correlation Matrix")

ax.tick_params(axis="x", labelsize=6)
ax.tick_params(axis="y", labelsize=6)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "04_feature_correlation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Highly correlated feature pairs

threshold = 0.95

upper_triangle = correlation_matrix.where(
    np.triu(
        np.ones(correlation_matrix.shape),
        k=1
    ).astype(bool)
)

correlated_pairs = (
    upper_triangle.stack()
    .rename("correlation")
    .reset_index()
)

correlated_pairs.columns = [
    "feature_1",
    "feature_2",
    "correlation"
]

correlated_pairs = correlated_pairs[
    correlated_pairs["correlation"].abs()
    >= threshold
].copy()

correlated_pairs["absolute_correlation"] = (
    correlated_pairs["correlation"].abs()
)

correlated_pairs = correlated_pairs.sort_values(
    "absolute_correlation",
    ascending=False
)

correlated_pairs.to_csv(
    TABLE_DIR / "highly_correlated_features.csv",
    index=False
)

print(
    "\nHighly correlated feature pairs:",
    len(correlated_pairs)
)

# Compare selected feature distributions

selected_features = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Packet Length Mean",
    "SYN Flag Count",
    "Flow IAT Mean"
]

available_features = [
    feature for feature in selected_features
    if feature in eda_df.columns
]

for i, feature in enumerate(
    available_features,
    start=5
):

    plot_df = eda_df[
        [feature, "Traffic_Type"]
    ].copy()

    plot_df = plot_df.dropna()

    # Signed log transformation for visualization
    plot_df["Transformed_Value"] = (
        np.sign(plot_df[feature])
        * np.log1p(np.abs(plot_df[feature]))
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        data=plot_df,
        x="Traffic_Type",
        y="Transformed_Value",
        hue="Traffic_Type",
        palette={
            "Benign": "steelblue",
            "Malicious": "coral"
        },
        legend=False,
        showfliers=False,
        ax=ax
    )

    ax.set_xlabel("Traffic class")
    ax.set_ylabel("Signed log-transformed value")
    ax.set_title(f"Feature Comparison: {feature}")

    safe_name = (
        feature.lower()
        .replace(" ", "_")
        .replace("/", "_")
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{i:02d}_{safe_name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# Final summary

print("EDA COMPLETED SUCCESSFULLY")

print(f"EDA sample size: {len(eda_df):,}")
print(f"Numerical features: {numeric_df.shape[1]}")
print(f"Constant features: {len(constant_features)}")

print(
    "Highly correlated feature pairs:",
    len(correlated_pairs)
)

print(f"\nFigures saved to: {FIGURE_DIR}")
print(f"Tables saved to: {TABLE_DIR}")
