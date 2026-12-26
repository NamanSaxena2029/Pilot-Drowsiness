import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, GroupKFold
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
    default="features_normal.csv",
    help="Feature CSV"
)

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

parser.add_argument(
    "--splits",
    type=int,
    default=5,
    help="Number of folds for random and clip-level evaluation"
)

parser.add_argument(
    "--train-stride",
    type=int,
    default=5,
    help="Use every kth training frame"
)

parser.add_argument(
    "--norm",
    choices=["driver", "none"],
    default="driver"
)

parser.add_argument(
    "--norm-first",
    type=int,
    default=None,
    help="Use first K frames of each stream for normalization"
)

args = parser.parse_args()

np.random.seed(args.seed)

print("\nLoading data...")

raw = F.load(args.csv)

df, feats_all = F.add_features(
    raw,
    args.norm,
    norm_first=args.norm_first
)

# Same feature family used in the paper:
# no_pose = removes yaw/pitch/roll
FEATS = F.pick(feats_all, "no_pose")

# Safety check
missing = [f for f in FEATS if f not in df.columns]

if missing:
    raise ValueError(
        f"Missing feature columns: {missing}"
    )

# Replace inf/nan values
df[FEATS] = (
    df[FEATS]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

df["driver"] = df["driver"].astype(str)
df["stream"] = df["stream"].astype(str)

df = df.sort_values(
    ["driver", "stream", "frame"]
).reset_index(drop=True)


print("\nDataset:")
print(f"Rows       : {len(df):,}")
print(f"Drivers    : {df['driver'].nunique()}")
print(f"Streams    : {df['stream'].nunique()}")
print(f"Features   : {len(FEATS)}")
print(f"Train step : {args.train_stride}")

print("\nDrivers:")
print(sorted(df["driver"].unique()))

print("\nClass distribution:")
print(df["label"].value_counts().sort_index())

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

    if not parts:
        return data.iloc[0:0].copy()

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

        "n_test": len(y_true),

        "drowsy_test": int(np.sum(y_true == 1)),

        "alert_test": int(np.sum(y_true == 0))
    }

def run_split(
    protocol,
    fold,
    train_df,
    test_df,
    test_driver=""
):

    train_used = training_subset(train_df)

    X_train = train_used[FEATS]
    y_train = train_used["label"]

    X_test = test_df[FEATS]
    y_test = test_df["label"]

    model = make_model()

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(X_test)

    y_score = model.predict_proba(
        X_test
    )[:, 1]

    result = calculate_metrics(
        y_test.to_numpy(),
        y_pred,
        y_score
    )

    result["protocol"] = protocol
    result["fold"] = fold
    result["test_driver"] = test_driver
    result["n_train"] = len(train_used)
    result["n_train_original"] = len(train_df)

    return result

print("\n" + "=" * 70)
print("1. RANDOM FRAME-LEVEL 5-FOLD")
print("=" * 70)

X = df[FEATS]
y = df["label"]

skf = StratifiedKFold(
    n_splits=args.splits,
    shuffle=True,
    random_state=args.seed
)

random_results = []

for fold, (train_idx, test_idx) in enumerate(
    skf.split(X, y),
    start=1
):

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    result = run_split(
        protocol="random_frame",
        fold=fold,
        train_df=train_df,
        test_df=test_df
    )

    random_results.append(result)

    print(
        f"Fold {fold}: "
        f"BAcc={result['balanced_accuracy']:.4f} | "
        f"Acc={result['accuracy']:.4f} | "
        f"MCC={result['mcc']:.4f} | "
        f"AUC={result['auc']:.4f}"
    )

print("\n" + "=" * 70)
print("2. CLIP-LEVEL 5-FOLD (GROUPED BY STREAM)")
print("=" * 70)

groups = df["stream"]

gkf = GroupKFold(
    n_splits=args.splits
)

clip_results = []

for fold, (train_idx, test_idx) in enumerate(
    gkf.split(X, y, groups=groups),
    start=1
):

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Verify that no stream occurs in both sets
    train_streams = set(train_df["stream"])
    test_streams = set(test_df["stream"])

    overlap = train_streams.intersection(
        test_streams
    )

    if overlap:
        raise RuntimeError(
            f"Clip leakage detected: {overlap}"
        )

    result = run_split(
        protocol="clip_level",
        fold=fold,
        train_df=train_df,
        test_df=test_df
    )

    clip_results.append(result)

    print(
        f"Fold {fold}: "
        f"BAcc={result['balanced_accuracy']:.4f} | "
        f"Acc={result['accuracy']:.4f} | "
        f"MCC={result['mcc']:.4f} | "
        f"AUC={result['auc']:.4f} | "
        f"Test clips={test_df['stream'].nunique()}"
    )

print("\n" + "=" * 70)
print("3. LEAVE-ONE-DRIVER-OUT (LODO)")
print("=" * 70)

drivers = sorted(
    df["driver"].unique()
)

lodo_results = []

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

    result = run_split(
        protocol="LODO",
        fold=fold,
        train_df=train_df,
        test_df=test_df,
        test_driver=driver
    )

    lodo_results.append(result)

    print(
        f"Driver {driver}: "
        f"BAcc={result['balanced_accuracy']:.4f} | "
        f"Acc={result['accuracy']:.4f} | "
        f"MCC={result['mcc']:.4f} | "
        f"AUC={result['auc']:.4f}"
    )

all_results = (
    random_results
    + clip_results
    + lodo_results
)

results_df = pd.DataFrame(
    all_results
)

results_df = results_df[
    [
        "protocol",
        "fold",
        "test_driver",
        "n_train",
        "n_train_original",
        "n_test",
        "drowsy_test",
        "alert_test",
        "accuracy",
        "balanced_accuracy",
        "drowsy_recall",
        "specificity",
        "mcc",
        "auc"
    ]
]

results_df.to_csv(
    "paper_revision_split_results.csv",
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
    .groupby("protocol")[metric_cols]
    .agg(["mean", "std"])
)

summary.to_csv(
    "paper_revision_split_summary.csv"
)

print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

for protocol in [
    "random_frame",
    "clip_level",
    "LODO"
]:

    r = results_df[
        results_df["protocol"] == protocol
    ]

    print(f"\n{protocol}")

    for metric in metric_cols:

        print(
            f"  {metric:20s}: "
            f"{r[metric].mean():.4f} "
            f"+/- {r[metric].std():.4f}"
        )

random_bacc = results_df[
    results_df["protocol"] == "random_frame"
]["balanced_accuracy"].mean()

clip_bacc = results_df[
    results_df["protocol"] == "clip_level"
]["balanced_accuracy"].mean()

lodo_bacc = results_df[
    results_df["protocol"] == "LODO"
]["balanced_accuracy"].mean()

print("\n" + "=" * 70)
print("BALANCED ACCURACY DIFFERENCES")
print("=" * 70)

print(
    f"Random Frame : {random_bacc:.4f}"
)

print(
    f"Clip-Level   : {clip_bacc:.4f}"
)

print(
    f"LODO         : {lodo_bacc:.4f}"
)

print(
    f"\nRandom - Clip : "
    f"{random_bacc - clip_bacc:+.4f}"
)

print(
    f"Random - LODO : "
    f"{random_bacc - lodo_bacc:+.4f}"
)

print(
    f"Clip - LODO   : "
    f"{clip_bacc - lodo_bacc:+.4f}"
)


print("\nFiles saved:")
print("paper_revision_split_results.csv")
print("paper_revision_split_summary.csv")