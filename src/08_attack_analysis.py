from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    confusion_matrix,
    f1_score
)


# Project configuration

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

MIN_SUPPORT = 30

# All tolerances expressed as proportions
F1_TOLERANCE = 0.002
MACRO_RECALL_TOLERANCE = 0.01
FPR_TOLERANCE = 0.0005

# Maximum FPR for the rare-attack candidate
RARE_ATTACK_MAX_FPR = 0.0025

EXPECTED_CONFIGURATIONS = 44

sns.set_theme(style="whitegrid")

print("=" * 65)
print("EXPERIMENT E5: ATTACK-SPECIFIC ANALYSIS")
print("=" * 65)

required_files = [

    TABLE_DIR / "feature_selection_results.csv",

    TABLE_DIR / "feature_selection_attack_results.csv",

    TABLE_DIR / "feature_selection_common_comparison.csv",

    TABLE_DIR / "feature_subset_overlap_audit.csv",

    TABLE_DIR / "feature_common_support.csv",

    TABLE_DIR / "feature_subsets.json"
]

for file in required_files:

    if not file.exists():

        raise FileNotFoundError(
            f"Missing Step 8 output: {file.name}. "
            "Complete 07_feature_selection.py first."
        )

results = pd.read_csv(
    TABLE_DIR / "feature_selection_results.csv"
)

attack_results = pd.read_csv(
    TABLE_DIR / "feature_selection_attack_results.csv"
)

overlap_audit = pd.read_csv(
    TABLE_DIR / "feature_subset_overlap_audit.csv"
)

with open(
    TABLE_DIR / "feature_subsets.json",
    encoding="utf-8"
) as file:

    feature_subsets = json.load(file)

KEYS = ["model", "strategy", "subset"]

full_results = results[

    results["population"] == "Full validation"

].copy()

common_results = results[

    results["population"] == "Common nonoverlap"

].copy()

assert not results.duplicated(
    KEYS + ["population"]
).any()

assert not attack_results.duplicated(
    KEYS + ["population", "attack_type"]
).any()

if len(full_results) != EXPECTED_CONFIGURATIONS:

    raise ValueError(

        f"Expected {EXPECTED_CONFIGURATIONS} "
        f"completed model configurations, "
        f"but found {len(full_results)}. "
        "Step 8 has not completed successfully."
    )

if len(common_results) != EXPECTED_CONFIGURATIONS:

    raise ValueError(
        "Common validation results are incomplete."
    )

assert not common_results["overlap_rows"].any()

assert len(
    full_results["evaluation_records"].unique()
) == 1

assert len(
    common_results["evaluation_records"].unique()
) == 1

assert set(map(tuple, full_results[KEYS].values)) == set(
    map(tuple, common_results[KEYS].values)
)

for filename in full_results["model_file"]:

    if not (MODEL_DIR / filename).exists():

        raise FileNotFoundError(
            f"Missing trained model: {filename}"
        )

print("\nStep 8 completion check: PASSED")

print(
    f"Completed model configurations: "
    f"{len(full_results)}"
)

print(
    f"Full validation records: "
    f"{full_results['evaluation_records'].iloc[0]:,}"
)

print(
    f"Common validation records: "
    f"{common_results['evaluation_records'].iloc[0]:,}"
)


# Wilson confidence interval

def wilson_interval(successes, total):

    if total <= 0:

        return np.nan, np.nan

    z = 1.959963984540054

    p = successes / total

    denominator = 1 + z**2 / total

    center = (
        p + z**2 / (2 * total)
    ) / denominator

    margin = (

        z * np.sqrt(

            p * (1 - p) / total

            + z**2 / (4 * total**2)
        )

    ) / denominator

    lower = max(0.0, center - margin)

    upper = min(1.0, center + margin)

    return lower, upper


# ==========================================
# 4. Attack difficulty classification
# ==========================================

def difficulty_label(recall):

    if pd.isna(recall):
        return "Not evaluated"

    if recall >= 0.99:
        return "Very well detected"

    elif recall >= 0.95:
        return "Well detected"

    elif recall >= 0.80:
        return "Moderately difficult"

    elif recall >= 0.50:
        return "Difficult"

    return "Very difficult"


# Calculate confidence intervals

confidence_intervals = [

    wilson_interval(
        int(row.detected),
        int(row.support)
    )

    for row in attack_results.itertuples()
]

attack_results["ci_lower"] = [

    interval[0]

    for interval in confidence_intervals
]

attack_results["ci_upper"] = [

    interval[1]

    for interval in confidence_intervals
]

attack_results["ci_width"] = (

    attack_results["ci_upper"]

    - attack_results["ci_lower"]
)

attack_results["miss_rate"] = (

    1 - attack_results["recall"]
)

attack_results["difficulty"] = (

    attack_results["recall"]
    .map(difficulty_label)
)

attack_results["support_status"] = np.where(

    attack_results["support"] < MIN_SUPPORT,

    "Limited support",

    "Support >= 30"
)

attack_results.to_csv(

    TABLE_DIR /
    "attack_recall_confidence_intervals.csv",

    index=False
)

print(
    "\nAttack-specific confidence intervals saved."
)


# ==========================================
# 6. Full-validation attack results
# ==========================================

full_attacks = attack_results[

    attack_results["population"] == "Full validation"

].copy()

common_attacks = attack_results[

    attack_results["population"] == "Common nonoverlap"

].copy()

assert len(full_attacks) > 0
assert len(common_attacks) > 0


# Attack difficulty across configurations

attack_difficulty = (

    full_attacks.groupby("attack_type")

    .agg(

        support=("support", "first"),

        mean_recall=("recall", "mean"),

        median_recall=("recall", "median"),

        minimum_recall=("recall", "min"),

        maximum_recall=("recall", "max"),

        std_recall=("recall", "std"),

        mean_missed=("missed", "mean")
    )

    .reset_index()
)

attack_difficulty["recall_range"] = (

    attack_difficulty["maximum_recall"]

    - attack_difficulty["minimum_recall"]
)

attack_difficulty["difficulty"] = (

    attack_difficulty["mean_recall"]

    .map(difficulty_label)
)

attack_difficulty["support_status"] = np.where(

    attack_difficulty["support"] < MIN_SUPPORT,

    "Limited support",

    "Support >= 30"
)

attack_difficulty = attack_difficulty.sort_values(

    "mean_recall",

    ascending=True
)

attack_difficulty.to_csv(

    TABLE_DIR /
    "attack_difficulty_summary.csv",

    index=False
)

print("\nATTACK DIFFICULTY SUMMARY")

print(

    attack_difficulty[[

        "attack_type",

        "support",

        "mean_recall",

        "minimum_recall",

        "maximum_recall",

        "difficulty"

    ]].to_string(index=False)
)


# Best-performing configuration per attack

best_attack_models = (

    full_attacks.sort_values(

        ["recall", "detected"],

        ascending=[False, False]

    )

    .drop_duplicates(
        subset=["attack_type"]
    )
)

best_attack_models.to_csv(

    TABLE_DIR /
    "best_model_per_attack.csv",

    index=False
)


# Feature-selection comparison table

metrics_to_compare = [

    "f1_score",

    "recall",

    "precision",

    "false_positive_rate",

    "macro_attack_recall",

    "macro_attack_recall_support30"
]

common_columns = KEYS + metrics_to_compare

comparison = full_results.merge(

    common_results[common_columns],

    on=KEYS,

    suffixes=("_full", "_common"),

    validate="one_to_one"
)

comparison = comparison.merge(

    overlap_audit[[

        "subset",

        "overlap_percent",

        "nonoverlap_rows"

    ]],

    on="subset",

    validate="many_to_one"
)


# Compare with full-feature references

reference_columns = [

    f"{metric}_{population}"

    for metric in [

        "f1_score",

        "macro_attack_recall_support30",

        "false_positive_rate"
    ]

    for population in ["full", "common"]
]

references = comparison[

    comparison["subset"] == "Full"

][

    ["model", "strategy"] + reference_columns

].copy()

references = references.rename(columns={

    column: f"reference_{column}"

    for column in reference_columns
})

comparison = comparison.merge(

    references,

    on=["model", "strategy"],

    validate="many_to_one"
)

for population in ["full", "common"]:

    comparison[
        f"f1_change_pp_{population}"
    ] = (

        comparison[
            f"f1_score_{population}"
        ]

        - comparison[
            f"reference_f1_score_{population}"
        ]

    ) * 100

    comparison[
        f"macro_change_pp_{population}"
    ] = (

        comparison[
            f"macro_attack_recall_support30_{population}"
        ]

        - comparison[
            f"reference_macro_attack_recall_support30_{population}"
        ]

    ) * 100

    comparison[
        f"fpr_change_pp_{population}"
    ] = (

        comparison[
            f"false_positive_rate_{population}"
        ]

        - comparison[
            f"reference_false_positive_rate_{population}"
        ]

    ) * 100


# Compact-model eligibility

comparison["compact_eligible"] = (

    comparison["subset"] != "Full"
)

for population in ["full", "common"]:

    comparison["compact_eligible"] &= (

        comparison[
            f"f1_change_pp_{population}"
        ] >= -F1_TOLERANCE * 100

    ) & (

        comparison[
            f"macro_change_pp_{population}"
        ] >= -MACRO_RECALL_TOLERANCE * 100

    ) & (

        comparison[
            f"fpr_change_pp_{population}"
        ] <= FPR_TOLERANCE * 100
    )

comparison["feature_reduction_percent"] = (

    1 -

    comparison["feature_count"]

    / len(feature_subsets["Full"])

) * 100

comparison.to_csv(

    TABLE_DIR /
    "attack_model_candidate_comparison.csv",

    index=False
)

print("\nELIGIBLE COMPACT MODELS")

print(

    comparison[comparison["compact_eligible"]][[

        "model",

        "strategy",

        "subset",

        "feature_count",

        "f1_score_full",

        "macro_attack_recall_support30_full",

        "false_positive_rate_full",

        "overlap_percent"

    ]].to_string(index=False)
)


# Select model candidates

candidates = []

def add_candidate(row, role):

    record = row.to_dict()

    record["candidate_role"] = role

    candidates.append(record)


for model_name in [

    "Decision Tree",

    "Random Forest"
]:

    group = comparison[

        comparison["model"] == model_name

    ].copy()

    assert not group.empty

    # Highest validation F1
    best_overall = group.sort_values(

        [

            "f1_score_full",

            "macro_attack_recall_support30_full",

            "false_positive_rate_full"
        ],

        ascending=[False, False, True]

    ).iloc[0]

    add_candidate(

        best_overall,

        f"Best Overall {model_name}"
    )

    # Smallest acceptable feature configuration
    compact = group[

        group["compact_eligible"]
    ]

    if not compact.empty:

        best_compact = compact.sort_values(

            [

                "feature_count",

                "f1_score_full",

                "false_positive_rate_full"
            ],

            ascending=[True, False, True]

        ).iloc[0]

        add_candidate(

            best_compact,

            f"Compact {model_name}"
        )

    else:

        fallback = group[

            group["subset"] == "Full"

        ].sort_values(

            "f1_score_full",

            ascending=False

        ).iloc[0]

        add_candidate(

            fallback,

            f"Compact {model_name} - Full Fallback"
        )


# ==========================================
# 13. Additional operating priorities
# ==========================================

rare_candidates = comparison[

    comparison["false_positive_rate_full"]

    <= RARE_ATTACK_MAX_FPR

].copy()

if not rare_candidates.empty:

    rare_best = rare_candidates.sort_values(

        [

            "macro_attack_recall_support30_full",

            "f1_score_full",

            "false_positive_rate_full"
        ],

        ascending=[False, False, True]

    ).iloc[0]

    add_candidate(

        rare_best,

        "Best Rare Attack Coverage"
    )

lowest_fpr = comparison.sort_values(

    [

        "false_positive_rate_full",

        "f1_score_full"
    ],

    ascending=[True, False]

).iloc[0]

add_candidate(

    lowest_fpr,

    "Lowest False Positive Rate"
)

candidate_df = pd.DataFrame(candidates)

candidate_df.to_csv(

    TABLE_DIR /
    "selected_model_candidates.csv",

    index=False
)

print("\nSELECTED MODEL CANDIDATES")

print(

    candidate_df[[

        "candidate_role",

        "model",

        "strategy",

        "subset",

        "feature_count",

        "f1_score_full",

        "macro_attack_recall_support30_full",

        "false_positive_rate_full"

    ]].to_string(index=False)
)


# ==========================================
# 14. Save candidate manifest
# ==========================================

manifest = []

for _, row in candidate_df.iterrows():

    manifest.append({

        "candidate_role":
            row["candidate_role"],

        "model":
            row["model"],

        "strategy":
            row["strategy"],

        "subset":
            row["subset"],

        "model_file":
            row["model_file"],

        "features":
            feature_subsets[row["subset"]],

        "feature_count":
            int(row["feature_count"]),

        "validation_f1":
            float(row["f1_score_full"]),

        "validation_fpr":
            float(row["false_positive_rate_full"])
    })

with open(

    TABLE_DIR /
    "selected_model_candidates.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        manifest,

        file,

        indent=4
    )


# Consolidate candidate attack results

candidate_keys = candidate_df[

    KEYS + ["candidate_role"]
]

candidate_attacks = full_attacks.merge(

    candidate_keys,

    on=KEYS,

    how="inner"
)

candidate_attacks.to_csv(

    TABLE_DIR /
    "candidate_attack_performance.csv",

    index=False
)

print("\nCANDIDATE ATTACK PERFORMANCE")

print(

    candidate_attacks[[

        "candidate_role",

        "attack_type",

        "support",

        "detected",

        "missed",

        "recall",

        "ci_lower",

        "ci_upper"

    ]].to_string(index=False)
)


# False-negative contribution

candidate_attacks["total_missed"] = (

    candidate_attacks.groupby(

        "candidate_role"

    )["missed"].transform("sum")
)

candidate_attacks["miss_contribution_percent"] = (

    100

    * candidate_attacks["missed"]

    / candidate_attacks["total_missed"].replace(

        0,

        np.nan
    )
).fillna(0)

false_negative_analysis = candidate_attacks.sort_values(

    ["candidate_role", "missed"],

    ascending=[True, False]
)

false_negative_analysis.to_csv(

    TABLE_DIR /
    "false_negative_contribution.csv",

    index=False
)


# Individual false-negative investigation

with open(

    DATA_DIR / "feature_columns.json",

    encoding="utf-8"

) as file:

    all_features = json.load(file)

validation = pd.read_parquet(

    DATA_DIR / "validation.parquet"

).reset_index(drop=True)

assert len(validation) == int(

    full_results["evaluation_records"].iloc[0]
)

y_val = validation["Target"].to_numpy()

assert set(y_val) == {0, 1}

prediction_records = []

processed_models = set()

for candidate in manifest:

    filename = candidate["model_file"]

    # Avoid repeating identical configurations
    if filename in processed_models:

        continue

    processed_models.add(filename)

    model = joblib.load(

        MODEL_DIR / filename
    )

    features = candidate["features"]

    assert set(features).issubset(

        all_features
    )

    X = validation[features].astype(

        "float32"
    )

    if hasattr(model, "feature_names_in_"):

        assert list(

            model.feature_names_in_

        ) == features

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[

        :, list(model.classes_).index(1)
    ]

    expected = full_results[

        full_results["model_file"] == filename

    ].iloc[0]

    actual_f1 = f1_score(

        y_val,

        predictions
    )

    assert np.isclose(

        actual_f1,

        expected["f1_score"],

        atol=1e-8,

        rtol=0

    ), f"Saved model mismatch: {filename}"

    errors = pd.DataFrame({

        "validation_row_id":

            np.arange(len(validation)),

        "model_file":

            filename,

        "attack_type":

            validation["Attack_Type"],

        "source_file":

            validation["Source_File"],

        "actual":

            y_val,

        "prediction":

            predictions,

        "attack_probability":

            probabilities
    })

    errors = errors[

        errors["actual"] != errors["prediction"]

    ].copy()

    errors["error_type"] = np.where(

        errors["actual"] == 1,

        "False Negative",

        "False Positive"
    )

    prediction_records.append(errors)

error_df = pd.concat(

    prediction_records,

    ignore_index=True
)

error_df.to_csv(

    TABLE_DIR /
    "candidate_misclassified_flows.csv",

    index=False
)

print(

    f"\nUnique candidate models audited: "
    f"{len(processed_models)}"
)


# Misclassification probability analysis

if not error_df.empty:

    probability_summary = (

        error_df.groupby([

            "model_file",

            "error_type",

            "attack_type"
        ])

        ["attack_probability"]

        .agg([

            "count",

            "mean",

            "median",

            "min",

            "max"
        ])

        .reset_index()
    )

else:

    probability_summary = pd.DataFrame(

        columns=[

            "model_file",

            "error_type",

            "attack_type",

            "count",

            "mean",

            "median",

            "min",

            "max"
        ]
    )

probability_summary.to_csv(

    TABLE_DIR /
    "misclassification_probability_summary.csv",

    index=False
)


# Plot overall attack difficulty

plot_data = attack_difficulty.sort_values(

    "mean_recall",

    ascending=True
)

fig, ax = plt.subplots(

    figsize=(11, 8)
)

bars = ax.barh(

    plot_data["attack_type"],

    plot_data["mean_recall"] * 100,

    color="steelblue"
)

ax.bar_label(

    bars,

    fmt="%.2f%%",

    padding=3,

    fontsize=8
)

ax.set_xlim(0, 115)

ax.set_xlabel(

    "Mean recall across model configurations (%)"
)

ax.set_title(

    "Relative Difficulty of Attack Categories"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /
    "e5_attack_difficulty.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# Candidate attack recall heatmap

heatmap = candidate_attacks.pivot(

    index="attack_type",

    columns="candidate_role",

    values="recall"
)

heatmap = heatmap.reindex(

    attack_difficulty["attack_type"]
)

fig, ax = plt.subplots(

    figsize=(14, 9)
)

sns.heatmap(

    heatmap * 100,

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

ax.set_xlabel("Candidate model")

ax.set_ylabel("Attack category")

ax.set_title(

    "Attack-Specific Detection of Selected Models"
)

plt.xticks(

    rotation=35,

    ha="right"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /
    "e5_candidate_attack_heatmap.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# Confidence interval plots

for model_name in [

    "Decision Tree",

    "Random Forest"
]:

    role = f"Best Overall {model_name}"

    selected = candidate_attacks[

        candidate_attacks["candidate_role"]

        == role

    ].sort_values(

        "recall"
    )

    labels = [

        f"{row.attack_type} (n={row.support})"

        for row in selected.itertuples()
    ]

    positions = np.arange(

        len(selected)
    )

    lower_error = np.maximum(

        0,

        selected["recall"]

        - selected["ci_lower"]
    )

    upper_error = np.maximum(

        0,

        selected["ci_upper"]

        - selected["recall"]
    )

    fig, ax = plt.subplots(

        figsize=(11, 8)
    )

    ax.errorbar(

        selected["recall"] * 100,

        positions,

        xerr=[

            lower_error * 100,

            upper_error * 100
        ],

        fmt="o",

        capsize=4,

        color="steelblue"
    )

    ax.set_yticks(

        positions,

        labels
    )

    ax.set_xlim(0, 105)

    ax.set_xlabel(

        "Attack Recall (%) with 95% Wilson CI"
    )

    ax.set_title(

        f"Attack Detection Uncertainty: {model_name}"
    )

    safe_name = model_name.lower().replace(

        " ", "_"
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR /

        f"e5_{safe_name}_confidence_intervals.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# False-negative contribution plots

for model_name in [

    "Decision Tree",

    "Random Forest"
]:

    role = f"Best Overall {model_name}"

    selected = candidate_attacks[

        candidate_attacks["candidate_role"]

        == role

    ].sort_values(

        "missed",

        ascending=True
    )

    fig, ax = plt.subplots(

        figsize=(11, 7)
    )

    bars = ax.barh(

        selected["attack_type"],

        selected["missed"],

        color="indianred"
    )

    ax.bar_label(

        bars,

        padding=3
    )

    ax.set_xlabel(

        "Number of missed malicious flows"
    )

    ax.set_title(

        f"False Negatives by Attack: {model_name}"
    )

    ax.margins(x=0.15)

    fig.tight_layout()

    safe_name = model_name.lower().replace(

        " ", "_"
    )

    fig.savefig(

        FIGURE_DIR /

        f"e5_{safe_name}_false_negatives.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 23. Feature count versus performance
# ==========================================

fig, ax = plt.subplots(

    figsize=(10, 7)
)

sns.scatterplot(

    data=comparison,

    x="feature_count",

    y=comparison["f1_score_full"] * 100,

    hue="model",

    style="strategy",

    s=90,

    ax=ax
)

ax.set_xlabel(

    "Number of input features"
)

ax.set_ylabel(

    "Validation F1-score (%)"
)

ax.set_title(

    "Feature Count versus Detection Performance"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /
    "e5_features_vs_f1.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# False alarms versus attack coverage

fig, ax = plt.subplots(

    figsize=(10, 7)
)

sns.scatterplot(

    data=comparison,

    x=comparison["false_positive_rate_full"] * 100,

    y=comparison[
        "macro_attack_recall_support30_full"
    ] * 100,

    hue="model",

    style="strategy",

    size="feature_count",

    sizes=(30, 180),

    ax=ax
)

ax.set_xlabel(

    "False Positive Rate (%)"
)

ax.set_ylabel(

    "Macro Attack Recall, Support >= 30 (%)"
)

ax.set_title(

    "Rare Attack Detection versus False Alarms"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /
    "e5_recall_fpr_tradeoff.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# Full versus common evaluation

plot_data = candidate_df.copy()

plot_data["Full validation"] = (

    plot_data["f1_score_full"] * 100
)

plot_data["Common nonoverlap"] = (

    plot_data["f1_score_common"] * 100
)

ax = plot_data.set_index(

    "candidate_role"

)[

    ["Full validation", "Common nonoverlap"]

].plot(

    kind="bar",

    figsize=(13, 6),

    rot=30
)

ax.set_ylabel(

    "F1-score (%)"
)

ax.set_xlabel("")

ax.set_title(

    "Candidate Performance Across Evaluation Populations"
)

ax.set_ylim(0, 110)

plt.xticks(ha="right")

plt.tight_layout()

plt.savefig(

    FIGURE_DIR /
    "e5_full_vs_common_f1.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================
# 26. Overlap versus performance
# ==========================================

fig, ax = plt.subplots(

    figsize=(10, 7)
)

sns.scatterplot(

    data=comparison,

    x="overlap_percent",

    y=comparison["f1_score_full"] * 100,

    hue="model",

    style="strategy",

    s=90,

    ax=ax
)

ax.set_xlabel(

    "Training-validation input overlap (%)"
)

ax.set_ylabel(

    "Full-validation F1-score (%)"
)

ax.set_title(

    "Reduced Feature Overlap versus Model Performance"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR /
    "e5_overlap_vs_performance.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# Save experimental configuration

config = {

    "random_state": RANDOM_STATE,

    "minimum_attack_support": MIN_SUPPORT,

    "confidence_interval": "Wilson 95%",

    "f1_tolerance": F1_TOLERANCE,

    "macro_recall_tolerance":

        MACRO_RECALL_TOLERANCE,

    "fpr_tolerance": FPR_TOLERANCE,

    "rare_attack_maximum_fpr":

        RARE_ATTACK_MAX_FPR,

    "completed_configurations":

        len(full_results),

    "test_evaluated": False
}

with open(

    TABLE_DIR /
    "attack_analysis_configuration.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        config,

        file,

        indent=4
    )


# Completion summary

print("\n" + "=" * 65)

print("ATTACK-SPECIFIC ANALYSIS COMPLETED")

print("=" * 65)

print(

    f"\nConfigurations analysed: "
    f"{len(full_results)}"
)

print(

    f"Candidate roles selected: "
    f"{len(candidate_df)}"
)

print(

    f"Unique candidate models: "
    f"{len(processed_models)}"
)

print(

    f"Attack categories analysed: "
    f"{full_attacks['attack_type'].nunique()}"
)

print("\nSelected candidates:")

for candidate in manifest:

    print(

        f"{candidate['candidate_role']}: "

        f"{candidate['model']} | "

        f"{candidate['strategy']} | "

        f"{candidate['subset']}"
    )

print("\nResults saved to:", TABLE_DIR)

print("Figures saved to:", FIGURE_DIR)

print("\nReserved test dataset remains unused.")
