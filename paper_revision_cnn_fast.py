import os
import copy
import random
import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score
)

CSV_PATH = "features_normal.csv"

SEED = 42

SEQ_LEN = 3

# Start every 5 frames instead of every frame
SEQUENCE_STRIDE = 5

IMAGE_SIZE = 160

BATCH_SIZE = 8

# Initial test run
EPOCHS = 3

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

VAL_FRACTION = 0.20

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice:", DEVICE)

if DEVICE.type == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

transform = transforms.Compose([
    transforms.ToPILImage(),

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

class CNN_LSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.cnn = models.mobilenet_v2(
            weights="IMAGENET1K_V1"
        )

        self.cnn.classifier = nn.Identity()

        # Freeze earlier MobileNet layers
        for param in self.cnn.features[:-4].parameters():
            param.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=1280,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(
            128,
            2
        )


    def forward(self, x):

        B, T, C, H, W = x.shape

        x = x.view(
            B * T,
            C,
            H,
            W
        )

        features = self.cnn(x)

        features = features.view(
            B,
            T,
            -1
        )

        out, _ = self.lstm(
            features
        )

        return self.fc(
            out[:, -1, :]
        )

class SequenceDataset(Dataset):

    def __init__(
        self,
        df,
        seq_len=3,
        sequence_stride=5,
        transform=None
    ):

        self.seq_len = seq_len

        self.sequence_stride = sequence_stride

        self.transform = transform

        self.samples = []

        for stream, group in df.groupby(
            "stream",
            sort=False
        ):

            group = group.sort_values(
                "frame"
            ).reset_index(drop=True)


            if len(group) < seq_len:
                continue


            for i in range(
                0,
                len(group) - seq_len + 1,
                sequence_stride
            ):

                seq = group.iloc[
                    i:i + seq_len
                ]


                paths = seq[
                    "image"
                ].tolist()


                label = int(
                    seq.iloc[-1]["label"]
                )


                self.samples.append(
                    (
                        paths,
                        label
                    )
                )


    def __len__(self):

        return len(self.samples)


    def __getitem__(self, idx):

        paths, label = self.samples[idx]

        images = []


        for path in paths:

            img = cv2.imread(
                path
            )


            if img is None:

                img = np.zeros(
                    (
                        IMAGE_SIZE,
                        IMAGE_SIZE,
                        3
                    ),
                    dtype=np.uint8
                )

            else:

                img = cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                )


            if self.transform:

                img = self.transform(
                    img
                )


            images.append(
                img
            )


        images = torch.stack(
            images
        )


        return (
            images,
            torch.tensor(
                label,
                dtype=torch.long
            )
        )

print("\nLoading dataset...")

df = pd.read_csv(
    CSV_PATH
)


required = [
    "image",
    "label",
    "driver",
    "stream",
    "frame"
]


missing = [
    c
    for c in required
    if c not in df.columns
]


if missing:

    raise ValueError(
        f"Missing columns: {missing}"
    )


df["image"] = (
    df["image"]
    .astype(str)
    .str.replace(
        "\\",
        os.sep,
        regex=False
    )
)


df["driver"] = (
    df["driver"]
    .astype(str)
)


df["stream"] = (
    df["stream"]
    .astype(str)
)


df = df.sort_values(
    [
        "driver",
        "stream",
        "frame"
    ]
).reset_index(drop=True)


print("\nDataset:")

print(
    "Rows   :",
    f"{len(df):,}"
)

print(
    "Drivers:",
    sorted(
        df["driver"].unique()
    )
)

print(
    "Streams:",
    df["stream"].nunique()
)

print(
    "Labels:"
)

print(
    df["label"].value_counts()
)

missing_images = 0

for path in df.head(
    1000
)["image"]:

    if not os.path.exists(path):

        missing_images += 1


if missing_images:

    print(
        "\nWARNING:",
        missing_images,
        "sampled image paths missing."
    )

else:

    print(
        "\nImage path check: OK"
    )

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler
):

    model.train()

    total_loss = 0.0

    correct = 0

    total = 0


    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        # Mixed precision
        with torch.amp.autocast(
            device_type="cuda",
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )


        if DEVICE.type == "cuda":

            scaler.scale(
                loss
            ).backward()

            scaler.step(
                optimizer
            )

            scaler.update()

        else:

            loss.backward()

            optimizer.step()


        total_loss += (
            loss.item()
            * labels.size(0)
        )


        preds = torch.argmax(
            outputs,
            dim=1
        )


        correct += (
            preds == labels
        ).sum().item()


        total += labels.size(0)


    return (
        total_loss / total,
        correct / total
    )

def evaluate(
    model,
    loader
):

    model.eval()

    y_true = []

    y_pred = []

    y_score = []


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )


            with torch.amp.autocast(
                device_type="cuda",
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(
                    images
                )


            probs = torch.softmax(
                outputs,
                dim=1
            )[:, 1]


            preds = torch.argmax(
                outputs,
                dim=1
            )


            y_true.extend(
                labels.numpy()
            )

            y_pred.extend(
                preds.cpu().numpy()
            )

            y_score.extend(
                probs.cpu().numpy()
            )


    y_true = np.array(
        y_true
    )

    y_pred = np.array(
        y_pred
    )

    y_score = np.array(
        y_score
    )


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

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "drowsy_recall":
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "specificity":
            specificity,

        "mcc":
            matthews_corrcoef(
                y_true,
                y_pred
            ),

        "auc":
            auc_value,

        "n_test":
            len(y_true)
    }

def make_loader(
    data,
    shuffle
):

    dataset = SequenceDataset(
        data,
        seq_len=SEQ_LEN,
        sequence_stride=SEQUENCE_STRIDE,
        transform=transform
    )


    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=(
            DEVICE.type == "cuda"
        )
    )


    return dataset, loader

def run_fold(
    test_driver,
    fold_number
):

    print("\n")
    print("=" * 70)

    print(
        f"FOLD {fold_number}/4"
    )

    print(
        f"TEST DRIVER: {test_driver}"
    )

    print("=" * 70)

    train_pool = df[
        df["driver"] != test_driver
    ].copy()


    test_df = df[
        df["driver"] == test_driver
    ].copy()

    streams = (
        train_pool[
            ["stream", "label"]
        ]
        .drop_duplicates(
            "stream"
        )
        .copy()
    )


    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VAL_FRACTION,
        random_state=SEED
    )


    train_idx, val_idx = next(
        splitter.split(
            streams,
            streams["label"],
            groups=streams["stream"]
        )
    )


    train_streams = set(
        streams.iloc[
            train_idx
        ]["stream"]
    )


    val_streams = set(
        streams.iloc[
            val_idx
        ]["stream"]
    )


    train_df = train_pool[
        train_pool["stream"].isin(
            train_streams
        )
    ].copy()


    val_df = train_pool[
        train_pool["stream"].isin(
            val_streams
        )
    ].copy()


    # Safety check

    assert train_streams.isdisjoint(
        val_streams
    )


    print(
        "\nTrain drivers:",
        sorted(
            train_df["driver"].unique()
        )
    )

    print(
        "Train streams:",
        len(train_streams)
    )

    print(
        "Validation streams:",
        len(val_streams)
    )

    print(
        "Test streams:",
        test_df["stream"].nunique()
    )

    train_dataset, train_loader = make_loader(
        train_df,
        True
    )


    val_dataset, val_loader = make_loader(
        val_df,
        False
    )


    test_dataset, test_loader = make_loader(
        test_df,
        False
    )


    print(
        "\nSequences:"
    )

    print(
        "Train:",
        len(train_dataset)
    )

    print(
        "Val  :",
        len(val_dataset)
    )

    print(
        "Test :",
        len(test_dataset)
    )

    model = CNN_LSTM().to(
        DEVICE
    )

    train_labels = np.array([
        label
        for _, label
        in train_dataset.samples
    ])


    class_counts = np.bincount(
        train_labels,
        minlength=2
    )


    total = class_counts.sum()


    weights = total / (
        2.0 * class_counts
    )


    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


    print(
        "\nClass counts:",
        class_counts.tolist()
    )


    print(
        "Class weights:",
        weights.tolist()
    )


    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )


    optimizer = torch.optim.AdamW(
        filter(
            lambda p:
                p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    best_bacc = -1.0

    best_state = None

    best_epoch = 0


    for epoch in range(
        1,
        EPOCHS + 1
    ):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )


        val_metrics = evaluate(
            model,
            val_loader
        )


        val_bacc = val_metrics[
            "balanced_accuracy"
        ]


        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Loss={train_loss:.4f} | "
            f"TrainAcc={train_acc:.4f} | "
            f"ValBAcc={val_bacc:.4f}"
        )


        if val_bacc > best_bacc:

            best_bacc = val_bacc

            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

    if best_state is not None:

        model.load_state_dict(
            best_state
        )


    print(
        f"\nBest validation BAcc: "
        f"{best_bacc:.4f}"
    )


    print(
        f"Best epoch: {best_epoch}"
    )

    test_metrics = evaluate(
        model,
        test_loader
    )


    print(
        "\nUNSEEN DRIVER TEST:"
    )


    print(
        f"Accuracy          : "
        f"{test_metrics['accuracy']:.4f}"
    )


    print(
        f"Balanced Accuracy : "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )


    print(
        f"Drowsy Recall     : "
        f"{test_metrics['drowsy_recall']:.4f}"
    )


    print(
        f"Specificity       : "
        f"{test_metrics['specificity']:.4f}"
    )


    print(
        f"MCC               : "
        f"{test_metrics['mcc']:.4f}"
    )


    print(
        f"AUC               : "
        f"{test_metrics['auc']:.4f}"
    )


    # -----------------------------------------------------
    # Save checkpoint
    # -----------------------------------------------------

    checkpoint_name = (
        f"paper_cnn_fast_driver_"
        f"{test_driver}.pth"
    )


    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "test_driver":
                test_driver,

            "best_epoch":
                best_epoch,

            "best_val_bacc":
                best_bacc,

            "test_metrics":
                test_metrics
        },
        checkpoint_name
    )


    return {

        "fold":
            fold_number,

        "test_driver":
            test_driver,

        "train_drivers":
            ",".join(
                sorted(
                    train_df["driver"].unique()
                )
            ),

        "train_streams":
            len(train_streams),

        "val_streams":
            len(val_streams),

        "test_streams":
            test_df["stream"].nunique(),

        "train_sequences":
            len(train_dataset),

        "val_sequences":
            len(val_dataset),

        "test_sequences":
            len(test_dataset),

        "best_epoch":
            best_epoch,

        "val_balanced_accuracy":
            best_bacc,

        "accuracy":
            test_metrics["accuracy"],

        "balanced_accuracy":
            test_metrics["balanced_accuracy"],

        "drowsy_recall":
            test_metrics["drowsy_recall"],

        "specificity":
            test_metrics["specificity"],

        "mcc":
            test_metrics["mcc"],

        "auc":
            test_metrics["auc"]
    }

drivers = sorted(
    df["driver"].unique()
)


all_results = []


for fold, test_driver in enumerate(
    drivers,
    start=1
):

    result = run_fold(
        test_driver,
        fold
    )

    all_results.append(
        result
    )

results_df = pd.DataFrame(
    all_results
)


results_df.to_csv(
    "paper_revision_cnn_fast_results.csv",
    index=False
)

print("\n")
print("=" * 70)

print(
    "FINAL CNN-LSTM LODO RESULTS"
)

print("=" * 70)


metrics = [
    "accuracy",
    "balanced_accuracy",
    "drowsy_recall",
    "specificity",
    "mcc",
    "auc"
]


for metric in metrics:

    mean = results_df[
        metric
    ].mean()

    std = results_df[
        metric
    ].std()


    print(
        f"{metric:20s}: "
        f"{mean:.4f} +/- {std:.4f}"
    )


print(
    "\nPer-driver results:"
)


print(
    results_df[
        [
            "test_driver",
            "accuracy",
            "balanced_accuracy",
            "drowsy_recall",
            "specificity",
            "mcc",
            "auc"
        ]
    ].to_string(
        index=False
    )
)


print(
    "\nSaved:"
)

print(
    "paper_revision_cnn_fast_results.csv"
)

print(
    "paper_cnn_fast_driver_*.pth"
)