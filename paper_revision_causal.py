import argparse
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score
)

import features_lodo as F

parser = argparse.ArgumentParser()

parser.add_argument(
    "--csv",
    default="features_normal.csv"
)

parser.add_argument(
    "--train-stride",
    type=int,
    default=5
)

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

args = parser.parse_args()

np.random.seed(args.seed)


def make_model():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "lr",
            LogisticRegression(
                C=0.5,
                class_weight="balanced",
                max_iter=3000,
                random_state=args.seed
            )
        )
    ])

def training_subset(data):

    if args.train_stride <= 1:
        return data.copy()

    parts = []

    for stream, g in data.groupby("stream", sort=False):

        g = g.sort_values("frame")

        parts.append(
            g.iloc[::args.train_stride]
        )

    return pd.concat(
        parts,
        ignore_index=True
    )


def calculate_metrics(y_true, y_pred, y_score):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    try:
        auc_value = roc_auc_score(
            y_true,
            y_score
        )
    except ValueError:
        auc_value = np.nan

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),

        "drowsy_recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "specificity": specificity,

        "mcc": matthews_corrcoef(
            y_true,
            y_pred
        ),

        "auc": auc_value,

        "n_test": len(y_true)
    }

def prepare_data(norm_first):

    raw = F.load(args.csv)

    df, feats_all = F.add_features(
        raw,
        "driver",
        norm_first=norm_first
    )

    feats = F.pick(
        feats_all,
        "no_pose"
    )

    missing = [
        f for f in feats
        if f not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    df[feats] = (
        df[feats]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    df["driver"] = df["driver"].astype(str)
    df["stream"] = df["stream"].astype(str)

    df = df.sort_values(
        ["driver", "stream", "frame"]
    ).reset_index(drop=True)

    return df, feats

def run_lodo(df, feats, calibration_name):

    drivers = sorted(
        df["driver"].unique()
    )

    results = []

    print("\n" + "-" * 70)
    print(
        f"Normalization: {calibration_name}"
    )
    print("-" * 70)

    for fold, driver in enumerate(
        drivers,
        start=1
    ):

        train_df = df[
            df["driver"] != driver
        ].copy()

        test_df = df[
            df["driver"] == driver
        ].copy()

        train_used = training_subset(
            train_df
        )

        model = make_model()

        model.fit(
            train_used[feats],
            train_used["label"]
        )

        y_true = test_df["label"].to_numpy()

        y_pred = model.predict(
            test_df[feats]
        )

        y_score = model.predict_proba(
            test_df[feats]
        )[:, 1]

        metrics = calculate_metrics(
            y_true,
            y_pred,
            y_score
        )

        metrics["normalization"] = calibration_name
        metrics["driver"] = driver
        metrics["fold"] = fold
        metrics["n_train"] = len(train_used)
        metrics["n_test"] = len(test_df)

        results.append(metrics)

        print(
            f"Driver {driver}: "
            f"BAcc={metrics['balanced_accuracy']:.4f} | "
            f"Acc={metrics['accuracy']:.4f} | "
            f"Recall={metrics['drowsy_recall']:.4f} | "
            f"Spec={metrics['specificity']:.4f} | "
            f"MCC={metrics['mcc']:.4f} | "
            f"AUC={metrics['auc']:.4f}"
        )

    return results

all_results = []

print("\n" + "=" * 70)
print("1. WHOLE-RECORDING NORMALIZATION")
print("=" * 70)

df, feats = prepare_data(
    norm_first=None
)

print(
    f"Rows={len(df):,} | "
    f"Features={len(feats)}"
)

results = run_lodo(
    df,
    feats,
    "whole_recording"
)

all_results.extend(results)

print("\n" + "=" * 70)
print("2. FIRST 300 FRAMES CALIBRATION")
print("=" * 70)

df, feats = prepare_data(
    norm_first=300
)

results = run_lodo(
    df,
    feats,
    "first_300"
)

all_results.extend(results)

print("\n" + "=" * 70)
print("3. FIRST 900 FRAMES CALIBRATION")
print("=" * 70)

df, feats = prepare_data(
    norm_first=900
)

results = run_lodo(
    df,
    feats,
    "first_900"
)

all_results.extend(results)

print("\n" + "=" * 70)
print("4. FIRST 1800 FRAMES CALIBRATION")
print("=" * 70)

df, feats = prepare_data(
    norm_first=1800
)

results = run_lodo(
    df,
    feats,
    "first_1800"
)

all_results.extend(results)

results_df = pd.DataFrame(
    all_results
)

results_df = results_df[
    [
        "normalization",
        "fold",
        "driver",
        "n_train",
        "n_test",
        "accuracy",
        "balanced_accuracy",
        "drowsy_recall",
        "specificity",
        "mcc",
        "auc"
    ]
]

results_df.to_csv(
    "paper_revision_causal_results.csv",
    index=False
)

metric_cols = [
    "accuracy",
    "balanced_accuracy",
    "drowsy_recall",
    "specificity",
    "mcc",
    "auc"
]

summary = (
    results_df
    .groupby("normalization")[metric_cols]
    .agg(["mean", "std"])
)

summary.to_csv(
    "paper_revision_causal_summary.csv"
)

print("\n" + "=" * 70)
print("CAUSAL CALIBRATION COMPARISON")
print("=" * 70)

for normalization in [
    "whole_recording",
    "first_300",
    "first_900",
    "first_1800"
]:

    r = results_df[
        results_df["normalization"] == normalization
    ]

    print(f"\n{normalization}")

    for metric in metric_cols:

        print(
            f"  {metric:20s}: "
            f"{r[metric].mean():.4f} "
            f"+/- {r[metric].std():.4f}"
        )

means = (
    results_df
    .groupby("normalization")[
        "balanced_accuracy"
    ]
    .mean()
)

baseline = means["whole_recording"]

print("\n" + "=" * 70)
print("BALANCED ACCURACY CHANGE")
print("=" * 70)

for normalization in [
    "whole_recording",
    "first_300",
    "first_900",
    "first_1800"
]:

    value = means[normalization]

    print(
        f"{normalization:18s}: "
        f"{value:.4f} "
        f"({(value - baseline):+.4f} vs whole-recording)"
    )


print("\nFiles saved:")
print("paper_revision_causal_results.csv")
print("paper_revision_causal_summary.csv")