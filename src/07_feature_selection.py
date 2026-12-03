from pathlib import Path
from time import perf_counter
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, balanced_accuracy_score,
    average_precision_score, roc_auc_score
)

# Configuration
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
TABLE = ROOT / "results/tables"
FIG = ROOT / "results/figures"
MODELS = ROOT / "models"

for folder in (TABLE, FIG, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
KS = (10, 20, 30)
RANK_SAMPLE = 30000
PERM_SAMPLE = 10000
CORR_THRESHOLD = 0.95
MIN_SUPPORT = 30
EXPECTED_CONFIGURATIONS = 44
REUSE_RANKINGS = True
STRATEGIES = {"Unweighted": None, "Class Balanced": "balanced"}

sns.set_theme(style="whitegrid")
experiment_start = perf_counter()

print("=" * 65)
print("EXPERIMENT E4: FEATURE SELECTION")
print("=" * 65)

# Load inputs
required_files = [
    DATA / "feature_columns.json",
    DATA / "train.parquet",
    DATA / "validation.parquet",
    MODELS / "decision_tree_tuned.joblib",
    MODELS / "random_forest_tuned.joblib"
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(f"Missing required input: {file}")

features = json.loads(
    (DATA / "feature_columns.json").read_text(encoding="utf-8")
)

assert len(features) == len(set(features))
assert len(features) >= max(KS)

excluded = {
    "target", "label", "attack_type", "source_file",
    "feature_hash", "flow id", "source ip",
    "destination ip", "timestamp"
}

assert not {f.strip().lower() for f in features} & excluded

train = pd.read_parquet(
    DATA / "train.parquet",
    columns=features + ["Target", "Attack_Type"]
).reset_index(drop=True)

val = pd.read_parquet(
    DATA / "validation.parquet",
    columns=features + ["Target", "Attack_Type"]
).reset_index(drop=True)

X = train[features].astype("float32") + np.float32(0)
V = val[features].astype("float32") + np.float32(0)
y = train.Target.to_numpy()
vy = val.Target.to_numpy()

assert set(y) == set(vy) == {0, 1}
assert np.isfinite(X.to_numpy()).all()
assert np.isfinite(V.to_numpy()).all()
assert np.array_equal(y, (train.Attack_Type != "BENIGN").astype(int))
assert np.array_equal(vy, (val.Attack_Type != "BENIGN").astype(int))

print("\nRequired input files: PASSED")
print(f"Training records: {len(X):,}")
print(f"Validation records: {len(V):,}")
print(f"Available features: {len(features)}")
print("\nTraining distribution:\n", pd.Series(y).value_counts().sort_index())
print("\nValidation distribution:\n", pd.Series(vy).value_counts().sort_index())

def overlap(cols):
    th = pd.util.hash_pandas_object(X[cols], index=False)
    vh = pd.util.hash_pandas_object(V[cols], index=False)
    return vh.isin(th).to_numpy()

assert not overlap(features).any(), "Full-feature overlap detected."
print("\nFull-feature overlap audit: PASSED")

base = {
    name: clone(joblib.load(MODELS / file))
    for name, file in [
        ("Decision Tree", "decision_tree_tuned.joblib"),
        ("Random Forest", "random_forest_tuned.joblib")
    ]
}

for estimator in base.values():
    estimator.set_params(class_weight=None)

print("Previously tuned models loaded successfully.")

# Feature ranking with cache
ranking_file = TABLE / "feature_selection_rankings.csv"

if REUSE_RANKINGS and ranking_file.exists():
    print("\nLoading cached feature rankings...", flush=True)
    rankings = pd.read_csv(ranking_file)
    assert rankings["feature"].tolist() == features, (
        "Cached rankings do not match current features."
    )
    mdi = rankings.set_index("feature")["mdi"]
    mi = rankings.set_index("feature")["mutual_information"]
    pi = rankings.set_index("feature")["permutation_f1_drop"]
    assert np.isfinite(mdi.to_numpy()).all()
    assert np.isfinite(mi.to_numpy()).all()
    assert np.isfinite(pi.to_numpy()).all()
    print("Cached feature rankings loaded successfully.")
else:
    fit_idx, rank_idx = train_test_split(
        np.arange(len(X)), test_size=0.25,
        stratify=y, random_state=SEED
    )
    rng = np.random.default_rng(SEED)
    mi_idx = rng.choice(
        fit_idx, size=min(RANK_SAMPLE, len(fit_idx)),
        replace=False
    )
    perm_idx = rng.choice(
        rank_idx, size=min(PERM_SAMPLE, len(rank_idx)),
        replace=False
    )

    print("\nCalculating MDI...", flush=True)
    ranker = clone(base["Random Forest"])
    ranker.fit(X.iloc[fit_idx], y[fit_idx])
    mdi = pd.Series(ranker.feature_importances_, index=features)

    print("Calculating mutual information...", flush=True)
    mi_sample = X.iloc[mi_idx]
    discrete = np.array([
        mi_sample[c].nunique() <= 32 for c in features
    ])
    mi = pd.Series(
        mutual_info_classif(
            mi_sample, y[mi_idx],
            discrete_features=discrete, random_state=SEED
        ), index=features
    )

    print("Calculating permutation importance...", flush=True)
    perm = permutation_importance(
        ranker, X.iloc[perm_idx], y[perm_idx],
        scoring="f1", n_repeats=3,
        random_state=SEED, n_jobs=1
    )
    pi = pd.Series(perm.importances_mean, index=features)

    rankings = pd.DataFrame({
        "feature": features,
        "mdi": mdi.values,
        "mutual_information": mi.values,
        "permutation_f1_drop": pi.values,
        "permutation_std": perm.importances_std
    })

    for c in ("mdi", "mutual_information", "permutation_f1_drop"):
        rankings[c + "_rank"] = rankings[c].rank(
            ascending=False, method="min"
        ).astype(int)

    rankings.to_csv(ranking_file, index=False)
    del ranker
    print("Feature rankings saved.")

for name, score in [("MDI", mdi), ("MI", mi), ("Permutation", pi)]:
    print(f"\nTop 10 {name} features:")
    print(score.sort_values(ascending=False).head(10))

# Feature subsets
sets = {"Full": features}

for label, score in [("MDI", mdi), ("MI", mi), ("Permutation", pi)]:
    ordered = score.sort_values(
        ascending=False, kind="stable"
    ).index.tolist()
    for k in KS:
        sets[f"{label}_{k}"] = ordered[:k]

# Optimized correlation calculation
print("\nCalculating correlation matrix using NumPy...", flush=True)
corr_start = perf_counter()

with np.errstate(divide="ignore", invalid="ignore"):
    corr_array = np.corrcoef(
        X.to_numpy(dtype=np.float64), rowvar=False
    )

corr = pd.DataFrame(
    np.abs(corr_array), index=features, columns=features
).fillna(0.0)

del corr_array

print(
    f"Correlation matrix completed in "
    f"{perf_counter() - corr_start:.2f} seconds.",
    flush=True
)

kept, removed = [], []

for c in mdi.sort_values(ascending=False, kind="stable").index:
    redundant = next(
        (a for a in kept if corr.loc[c, a] >= CORR_THRESHOLD),
        None
    )
    if redundant is None:
        kept.append(c)
    else:
        removed.append({
            "removed": c,
            "retained": redundant,
            "absolute_correlation": corr.loc[c, redundant]
        })

sets["Correlation"] = kept

pd.DataFrame(
    removed,
    columns=["removed", "retained", "absolute_correlation"]
).to_csv(TABLE / "correlation_removed_features.csv", index=False)

(TABLE / "feature_subsets.json").write_text(
    json.dumps(sets, indent=2), encoding="utf-8"
)

assert len(sets) == 11

print("\nFEATURE SUBSETS")
for name, cols in sets.items():
    print(f"{name:<20} {len(cols):>4} features")

# Overlap audit
print("\nAuditing feature subset overlap...", flush=True)
masks = {}

for name, cols in sets.items():
    masks[name] = overlap(cols)
    print(f"{name:<20} Overlap: {masks[name].sum():,}", flush=True)

common = ~np.logical_or.reduce(list(masks.values()))

assert common.any(), "No common nonoverlapping records."
assert set(vy[common]) == {0, 1}, "Common population lacks both classes."
assert all(not mask[common].any() for mask in masks.values())

audit = pd.DataFrame([
    {
        "subset": name,
        "feature_count": len(sets[name]),
        "overlap_rows": int(mask.sum()),
        "overlap_percent": 100 * mask.mean(),
        "nonoverlap_rows": int((~mask).sum()),
        "common_rows": int(common.sum())
    }
    for name, mask in masks.items()
])

audit.to_csv(TABLE / "feature_subset_overlap_audit.csv", index=False)

pop = pd.DataFrame({
    "attack_type": val.Attack_Type,
    "common": common
})

support_table = pop.groupby("attack_type")["common"].agg(
    full_count="size", common_count="sum"
)

support_table["excluded_count"] = (
    support_table["full_count"] - support_table["common_count"]
)

support_table["retention_percent"] = (
    100 * support_table["common_count"] / support_table["full_count"]
)

support_table.to_csv(TABLE / "feature_common_support.csv")

print("\nOVERLAP AUDIT")
print(audit.to_string(index=False))
print(f"\nCommon records: {common.sum():,} of {len(V):,}")
print(f"Common retention: {100 * common.mean():.2f}%")
print("\nAttack support:\n", support_table.to_string())

results = []
attack_results = []

# Model evaluation
def evaluate_model(estimator, X_eval, y_eval, attack_types,
                   model_name, strategy, subset_name, cols,
                   population, overlap_rows, model_file,
                   training_time):

    start = perf_counter()
    predictions = estimator.predict(X_eval)
    prediction_time = perf_counter() - start

    probabilities = estimator.predict_proba(X_eval)[
        :, list(estimator.classes_).index(1)
    ]

    tn, fp, fn, tp = confusion_matrix(
        y_eval, predictions, labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if fp + tn else np.nan
    attack_recalls, supported_recalls = [], []
    attack_types = np.asarray(attack_types)

    for attack in sorted(np.unique(attack_types)):
        if attack == "BENIGN":
            continue

        mask = attack_types == attack
        support = int(mask.sum())

        if support == 0:
            continue

        detected = int((predictions[mask] == 1).sum())
        missed = support - detected
        recall = detected / support

        attack_recalls.append(recall)

        if support >= MIN_SUPPORT:
            supported_recalls.append(recall)

        attack_results.append({
            "model": model_name,
            "strategy": strategy,
            "subset": subset_name,
            "population": population,
            "attack_type": attack,
            "feature_count": len(cols),
            "support": support,
            "detected": detected,
            "missed": missed,
            "recall": recall,
            "model_file": model_file
        })

    results.append({
        "model": model_name,
        "strategy": strategy,
        "subset": subset_name,
        "population": population,
        "feature_count": len(cols),
        "evaluation_records": len(y_eval),
        "overlap_rows": int(overlap_rows),
        "accuracy": accuracy_score(y_eval, predictions),
        "precision": precision_score(y_eval, predictions, zero_division=0),
        "recall": recall_score(y_eval, predictions, zero_division=0),
        "f1_score": f1_score(y_eval, predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_eval, predictions),
        "roc_auc": roc_auc_score(y_eval, probabilities),
        "average_precision": average_precision_score(y_eval, probabilities),
        "false_positive_rate": fpr,
        "macro_attack_recall": (
            np.mean(attack_recalls) if attack_recalls else np.nan
        ),
        "macro_attack_recall_support30": (
            np.mean(supported_recalls) if supported_recalls else np.nan
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "prediction_time_per_record_ms": (
            1000 * prediction_time / len(y_eval)
        ),
        "model_file": model_file
    })

# Train all 44 configurations
total_configs = len(base) * len(STRATEGIES) * len(sets)
assert total_configs == EXPECTED_CONFIGURATIONS
completed = 0

print("\n" + "=" * 65)
print("FEATURE SUBSET MODEL TRAINING")
print("=" * 65)
print(f"Total configurations: {total_configs}")

for model_name, template in base.items():
    for strategy, class_weight in STRATEGIES.items():
        for subset_name, cols in sets.items():
            completed += 1

            print(
                f"\n[{completed}/{total_configs}] "
                f"{model_name} | {strategy} | "
                f"{subset_name} | {len(cols)} features",
                flush=True
            )

            estimator = clone(template)
            estimator.set_params(class_weight=class_weight)

            start = perf_counter()
            estimator.fit(X[cols], y)
            training_time = perf_counter() - start

            safe_model = re.sub(
                r"[^a-z0-9]+", "_", model_name.lower()
            ).strip("_")
            safe_strategy = re.sub(
                r"[^a-z0-9]+", "_", strategy.lower()
            ).strip("_")

            model_file = (
                f"fs_{safe_model}_{safe_strategy}_"
                f"{subset_name.lower()}.joblib"
            )

            joblib.dump(estimator, MODELS / model_file, compress=3)

            evaluate_model(
                estimator, V[cols], vy, val.Attack_Type,
                model_name, strategy, subset_name, cols,
                "Full validation", masks[subset_name].sum(),
                model_file, training_time
            )

            evaluate_model(
                estimator, V.loc[common, cols], vy[common],
                val.loc[common, "Attack_Type"],
                model_name, strategy, subset_name, cols,
                "Common nonoverlap", 0,
                model_file, training_time
            )

            print(f"Training time: {training_time:.2f} seconds", flush=True)
            print(f"Full F1: {results[-2]['f1_score']:.6f}", flush=True)
            print(f"Common F1: {results[-1]['f1_score']:.6f}", flush=True)
            print(f"Full FPR: {results[-2]['false_positive_rate']:.6f}")

            pd.DataFrame(results).to_csv(
                TABLE / "feature_selection_results.csv", index=False
            )
            pd.DataFrame(attack_results).to_csv(
                TABLE / "feature_selection_attack_results.csv", index=False
            )

            del estimator

# Verify experiment completion
results_df = pd.DataFrame(results)
attack_df = pd.DataFrame(attack_results)
KEYS = ["model", "strategy", "subset"]

full_results = results_df[
    results_df["population"] == "Full validation"
].copy()

common_results = results_df[
    results_df["population"] == "Common nonoverlap"
].copy()

assert len(full_results) == EXPECTED_CONFIGURATIONS
assert len(common_results) == EXPECTED_CONFIGURATIONS
assert len(results_df) == 2 * EXPECTED_CONFIGURATIONS
assert not results_df.duplicated(KEYS + ["population"]).any()
assert not attack_df.duplicated(
    KEYS + ["population", "attack_type"]
).any()
assert not common_results["overlap_rows"].any()

assert set(map(tuple, full_results[KEYS].values)) == set(
    map(tuple, common_results[KEYS].values)
)

for filename in full_results["model_file"]:
    assert (MODELS / filename).exists()

results_df.to_csv(
    TABLE / "feature_selection_results.csv", index=False
)
attack_df.to_csv(
    TABLE / "feature_selection_attack_results.csv", index=False
)

metrics = [
    "f1_score", "accuracy", "precision", "recall",
    "balanced_accuracy", "roc_auc", "average_precision",
    "false_positive_rate", "macro_attack_recall",
    "macro_attack_recall_support30"
]

comparison = full_results.merge(
    common_results[KEYS + metrics],
    on=KEYS, suffixes=("_full", "_common"),
    validate="one_to_one"
)

comparison["f1_difference_pp"] = (
    comparison["f1_score_common"] - comparison["f1_score_full"]
) * 100

comparison["feature_reduction_percent"] = (
    1 - comparison["feature_count"] / len(features)
) * 100

comparison.to_csv(
    TABLE / "feature_selection_common_comparison.csv", index=False
)

print("\nExperiment completion checks: PASSED")
print("Final experiment tables saved.")

# Visualizations
def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

importance_plots = [
    (mdi, "Mean Decrease in Impurity", "MDI importance",
     "e4_mdi_importance.png"),
    (mi, "Mutual Information", "Mutual information",
     "e4_mutual_information.png"),
    (pi, "Permutation Importance", "Mean held-out training F1 decrease",
     "e4_permutation_importance.png")
]

for scores, title, xlabel, filename in importance_plots:
    selected = scores.nlargest(20).sort_values()
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(selected.index, selected.values, color="steelblue")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Feature")
    ax.set_title(f"Top 20 Features: {title}")
    save_figure(fig, filename)

top_features = mdi.nlargest(min(20, len(features))).index.tolist()
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(
    corr.loc[top_features, top_features],
    cmap="coolwarm", vmin=0, vmax=1,
    square=True, ax=ax
)
ax.set_title("Absolute Correlation of Top 20 Features")
save_figure(fig, "e4_feature_correlation.png")

plot_audit = audit.sort_values("overlap_percent")
fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(
    plot_audit["subset"], plot_audit["overlap_percent"],
    color="steelblue"
)
ax.bar_label(bars, fmt="%.2f%%", padding=3)
ax.set_xlabel("Validation records overlapping training (%)")
ax.set_ylabel("Feature subset")
ax.set_title("Training-Validation Overlap After Feature Reduction")
ax.set_xlim(0, max(1, plot_audit["overlap_percent"].max() * 1.2))
save_figure(fig, "e4_feature_subset_overlap.png")

plot_results = full_results.copy()
plot_results["configuration"] = (
    plot_results["model"] + " | " + plot_results["strategy"]
)
plot_results["f1_percent"] = 100 * plot_results["f1_score"]

fig, ax = plt.subplots(figsize=(15, 8))
sns.barplot(
    data=plot_results, x="subset", y="f1_percent",
    hue="configuration", ax=ax
)
ax.set_xlabel("Feature subset")
ax.set_ylabel("F1-score (%)")
ax.set_title("Feature Selection Performance: Full Validation")
ax.set_ylim(0, 105)
plt.xticks(rotation=40, ha="right")
ax.legend(title="Model configuration", loc="lower right")
save_figure(fig, "e4_feature_selection_f1.png")

fig, ax = plt.subplots(figsize=(10, 8))
sns.scatterplot(
    data=comparison, x="f1_score_full", y="f1_score_common",
    hue="model", style="strategy", size="feature_count",
    sizes=(40, 180), ax=ax
)
lower = max(
    0, min(
        comparison["f1_score_full"].min(),
        comparison["f1_score_common"].min()
    ) - 0.01
)
ax.plot([lower, 1], [lower, 1], "--", color="black")
ax.set_xlim(lower, 1.005)
ax.set_ylim(lower, 1.005)
ax.set_xlabel("Full validation F1-score")
ax.set_ylabel("Common nonoverlap F1-score")
ax.set_title("Performance With and Without Projected Input Overlap")
save_figure(fig, "e4_full_vs_common_validation.png")

fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(
    data=full_results, x="feature_count", y="f1_score",
    hue="model", style="strategy", s=100, ax=ax
)
ax.set_xlabel("Number of input features")
ax.set_ylabel("Validation F1-score")
ax.set_title("Feature Dimensionality versus Detection Performance")
save_figure(fig, "e4_feature_count_vs_f1.png")

fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(
    data=full_results, x="feature_count", y="training_time_seconds",
    hue="model", style="strategy", s=100, ax=ax
)
ax.set_xlabel("Number of input features")
ax.set_ylabel("Training time (seconds)")
ax.set_title("Computational Cost of Feature Selection")
save_figure(fig, "e4_feature_count_vs_training_time.png")

fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(
    data=full_results, x="false_positive_rate",
    y="macro_attack_recall_support30",
    hue="model", style="strategy",
    size="feature_count", sizes=(40, 180), ax=ax
)
ax.set_xlabel("False positive rate")
ax.set_ylabel("Macro attack recall (support >= 30)")
ax.set_title("False Alarms versus Attack Detection Coverage")
save_figure(fig, "e4_fpr_vs_attack_recall.png")

# Save configuration
total_runtime = perf_counter() - experiment_start

configuration = {
    "random_state": SEED,
    "feature_subset_sizes": list(KS),
    "mutual_information_sample": RANK_SAMPLE,
    "permutation_sample": PERM_SAMPLE,
    "permutation_repeats": 3,
    "correlation_threshold": CORR_THRESHOLD,
    "minimum_attack_support": MIN_SUPPORT,
    "original_feature_count": len(features),
    "training_records": len(X),
    "validation_records": len(V),
    "common_validation_records": int(common.sum()),
    "common_validation_retention_percent": float(100 * common.mean()),
    "training_strategies": STRATEGIES,
    "number_of_feature_subsets": len(sets),
    "completed_configurations": len(full_results),
    "evaluation_records": len(results_df),
    "total_runtime_seconds": total_runtime,
    "test_evaluated": False
}

(TABLE / "feature_selection_configuration.json").write_text(
    json.dumps(configuration, indent=4), encoding="utf-8"
)

required_outputs = [
    "feature_selection_results.csv",
    "feature_selection_attack_results.csv",
    "feature_selection_common_comparison.csv",
    "feature_subset_overlap_audit.csv",
    "feature_common_support.csv",
    "feature_subsets.json"
]

for filename in required_outputs:
    assert (TABLE / filename).exists(), f"Missing output: {filename}"

print("\n" + "=" * 65)
print("FEATURE SELECTION EXPERIMENT COMPLETED")
print("=" * 65)
print(f"Completed configurations: {len(full_results)}")
print(f"Evaluation records: {len(results_df)}")
print(f"Full validation configurations: {len(full_results)}")
print(f"Common validation configurations: {len(common_results)}")
print(f"Saved models: {full_results['model_file'].nunique()}")
print(f"Common validation records: {common.sum():,}")
print(f"Total runtime: {total_runtime / 60:.2f} minutes")

summary_columns = [
    "model", "strategy", "subset", "feature_count",
    "accuracy", "f1_score", "false_positive_rate",
    "macro_attack_recall_support30"
]

print("\nTOP 10 FULL VALIDATION CONFIGURATIONS")
print(
    full_results.sort_values(
        "f1_score", ascending=False
    )[summary_columns].head(10).to_string(index=False)
)

print("\nTOP 10 COMMON VALIDATION CONFIGURATIONS")
print(
    common_results.sort_values(
        "f1_score", ascending=False
    )[summary_columns].head(10).to_string(index=False)
)

print("\nREQUIRED OUTPUT FILES")
for filename in required_outputs:
    print(f"[OK] {filename}")

print("\nResults saved to:", TABLE)
print("Figures saved to:", FIG)
print("Models saved to:", MODELS)
print("\nReserved test dataset remains unused.")
print("Ready to execute 08_attack_analysis.py.")
