import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix
)

CSV_PATH = "features_normal.csv"

IMAGE_ROOT = "data/cropped_mp"

IMAGE_SIZE = 160
SEQ_LEN = 3
SEQUENCE_STRIDE = 5

BATCH_SIZE = 8
LR = 1e-4
WEIGHT_DECAY = 1e-4

MAX_EPOCHS = 5

VAL_SIZE = 0.20
SEED = 42

NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

def get_image_path(image_name):
    """
    Finds image inside:
        data/cropped_mp/notdrowsy/
        data/cropped_mp/drowsy/
    """

    path0 = os.path.join(IMAGE_ROOT, "notdrowsy", image_name)

    if os.path.exists(path0):
        return path0

    path1 = os.path.join(IMAGE_ROOT, "drowsy", image_name)

    if os.path.exists(path1):
        return path1

    return None

class SequenceDataset(Dataset):

    def __init__(self, df, transform=None):

        self.transform = transform
        self.samples = []

        df = df.copy()

        df["driver"] = df["driver"].astype(str)
        df["stream"] = df["stream"].astype(str)

        df = df.sort_values(
            ["stream", "frame"]
        )

        # Create sequences separately inside every stream
        for stream_id, group in df.groupby("stream"):

            group = group.sort_values("frame").reset_index(drop=True)

            if len(group) < SEQ_LEN:
                continue

            for start in range(
                0,
                len(group) - SEQ_LEN + 1,
                SEQUENCE_STRIDE
            ):

                seq = group.iloc[
                    start:start + SEQ_LEN
                ]

                image_paths = []

                valid = True

                for _, row in seq.iterrows():

                    path = get_image_path(
                        os.path.basename(str(row["image"]))
                    )

                    if path is None:
                        valid = False
                        break

                    image_paths.append(path)

                if not valid:
                    continue

                label = int(seq.iloc[-1]["label"])

                self.samples.append(
                    (image_paths, label)
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_paths, label = self.samples[index]

        images = []

        for path in image_paths:

            image = Image.open(path).convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

            images.append(image)

        images = torch.stack(images)

        return images, torch.tensor(
            label,
            dtype=torch.long
        )

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class CNNLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        self.cnn = backbone.features

        # Freeze backbone initially
        for param in self.cnn.parameters():
            param.requires_grad = False

        # Unfreeze last four blocks
        for block in self.cnn[-4:]:
            for param in block.parameters():
                param.requires_grad = True

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.feature_dim = 1280

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(
            128,
            2
        )

    def forward(self, x):

        # x:
        # batch x sequence x channel x height x width

        batch_size = x.size(0)
        seq_len = x.size(1)

        x = x.view(
            batch_size * seq_len,
            x.size(2),
            x.size(3),
            x.size(4)
        )

        x = self.cnn(x)

        x = self.pool(x)

        x = x.view(
            batch_size,
            seq_len,
            -1
        )

        x, _ = self.lstm(x)

        x = x[:, -1, :]

        x = self.fc(x)

        return x

def calculate_metrics(y_true, y_pred, y_prob):

    acc = accuracy_score(
        y_true,
        y_pred
    )

    bacc = balanced_accuracy_score(
        y_true,
        y_pred
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    mcc = matthews_corrcoef(
        y_true,
        y_pred
    )

    try:
        auc = roc_auc_score(
            y_true,
            y_prob
        )
    except Exception:
        auc = np.nan

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "drowsy_recall": recall,
        "specificity": specificity,
        "mcc": mcc,
        "auc": auc
    }

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler
):

    model.train()

    total_loss = 0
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

        optimizer.zero_grad()

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        total_loss += (
            loss.item() * labels.size(0)
        )

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return (
        total_loss / total,
        correct / total
    )

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion=None
):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    total_loss = 0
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

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)

            if criterion is not None:
                loss = criterion(
                    outputs,
                    labels
                )

        if criterion is not None:
            total_loss += (
                loss.item() * labels.size(0)
            )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[:, 1]

        predictions = outputs.argmax(
            dim=1
        )

        y_true.extend(
            labels.cpu().numpy()
        )

        y_pred.extend(
            predictions.cpu().numpy()
        )

        y_prob.extend(
            probabilities.cpu().numpy()
        )

        total += labels.size(0)

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    if criterion is not None:
        metrics["loss"] = (
            total_loss / total
        )

    return metrics

def get_class_weights(df):

    counts = df["label"].value_counts()

    n0 = counts.get(0, 1)
    n1 = counts.get(1, 1)

    total = n0 + n1

    w0 = total / (2 * n0)
    w1 = total / (2 * n1)

    return torch.tensor(
        [w0, w1],
        dtype=torch.float32
    ).to(DEVICE)

print()
print("=" * 70)
print("FINAL CNN-LSTM LODO EXPERIMENT")
print("=" * 70)

print()
print("Device:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print()
print("Loading dataset...")

df = pd.read_csv(
    CSV_PATH
)

df["driver"] = (
    df["driver"]
    .astype(str)
    .str.replace(
        ".0",
        "",
        regex=False
    )
)

df["stream"] = (
    df["stream"]
    .astype(str)
)

df = df.sort_values(
    ["stream", "frame"]
).reset_index(drop=True)


drivers = sorted(
    df["driver"].unique()
)

print()
print("Dataset:")
print("Rows   :", len(df))
print("Drivers:", drivers)
print(
    "Streams:",
    df["stream"].nunique()
)

print()
print("Labels:")
print(
    df["label"].value_counts()
)

test_image = os.path.basename(
    str(df.iloc[0]["image"])
)

test_path = get_image_path(
    test_image
)

if test_path is None:

    raise FileNotFoundError(
        "Image path check failed: "
        + test_image
    )

print()
print("Image path check: OK")

all_results = []

for fold, test_driver in enumerate(
    drivers,
    start=1
):

    print()
    print("=" * 70)
    print(
        f"FOLD {fold}/{len(drivers)}"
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

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VAL_SIZE,
        random_state=SEED
    )

    train_idx, val_idx = next(
        splitter.split(
            train_pool,
            groups=train_pool["stream"]
        )
    )

    train_df = train_pool.iloc[
        train_idx
    ].copy()

    val_df = train_pool.iloc[
        val_idx
    ].copy()


    train_streams = sorted(
        train_df["stream"].unique()
    )

    val_streams = sorted(
        val_df["stream"].unique()
    )

    test_streams = sorted(
        test_df["stream"].unique()
    )


    print()
    print(
        "Train drivers:",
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
        len(test_streams)
    )

    train_dataset = SequenceDataset(
        train_df,
        transform
    )

    val_dataset = SequenceDataset(
        val_df,
        transform
    )

    test_dataset = SequenceDataset(
        test_df,
        transform
    )


    print()
    print("Sequences:")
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


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    model = CNNLSTM().to(DEVICE)

    class_weights = get_class_weights(
        train_df
    )

    print()
    print(
        "Class weights:",
        class_weights.detach()
        .cpu()
        .numpy()
        .tolist()
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    best_val_bacc = -1
    best_epoch = 1

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        train_loss, train_acc = (
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                scaler
            )
        )

        val_metrics = evaluate(
            model,
            val_loader
        )

        print(
            f"Epoch {epoch}/{MAX_EPOCHS} | "
            f"Loss={train_loss:.4f} | "
            f"TrainAcc={train_acc:.4f} | "
            f"ValBAcc="
            f"{val_metrics['balanced_accuracy']:.4f}"
        )

        if (
            val_metrics[
                "balanced_accuracy"
            ]
            > best_val_bacc
        ):

            best_val_bacc = (
                val_metrics[
                    "balanced_accuracy"
                ]
            )

            best_epoch = epoch


    print()
    print(
        "Best validation BAcc:",
        f"{best_val_bacc:.4f}"
    )

    print(
        "Selected epoch:",
        best_epoch
    )

    print()
    print(
        "Retraining on ALL 3 training drivers..."
    )

    full_train_dataset = SequenceDataset(
        train_pool,
        transform
    )

    full_train_loader = DataLoader(
        full_train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    final_test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )


    print(
        "Full training sequences:",
        len(full_train_dataset)
    )

    final_model = CNNLSTM().to(
        DEVICE
    )

    final_class_weights = (
        get_class_weights(train_pool)
    )

    final_criterion = (
        nn.CrossEntropyLoss(
            weight=final_class_weights
        )
    )

    final_optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            final_model.parameters()
        ),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    final_scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    for epoch in range(
        1,
        best_epoch + 1
    ):

        loss, acc = train_one_epoch(
            final_model,
            full_train_loader,
            final_optimizer,
            final_criterion,
            final_scaler
        )

        print(
            f"Final Train Epoch "
            f"{epoch}/{best_epoch} | "
            f"Loss={loss:.4f} | "
            f"TrainAcc={acc:.4f}"
        )

    test_metrics = evaluate(
        final_model,
        final_test_loader,
        final_criterion
    )


    print()
    print(
        "UNSEEN DRIVER FINAL TEST:"
    )

    print(
        "Accuracy          :",
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        "Balanced Accuracy :",
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    print(
        "Drowsy Recall     :",
        f"{test_metrics['drowsy_recall']:.4f}"
    )

    print(
        "Specificity       :",
        f"{test_metrics['specificity']:.4f}"
    )

    print(
        "MCC               :",
        f"{test_metrics['mcc']:.4f}"
    )

    print(
        "AUC               :",
        f"{test_metrics['auc']:.4f}"
    )

    checkpoint_path = (
        f"paper_cnn_final_driver_"
        f"{test_driver}.pth"
    )

    torch.save(
        final_model.state_dict(),
        checkpoint_path
    )

    result = {
        "test_driver": test_driver,
        "best_epoch": best_epoch,
        "val_bacc": best_val_bacc,
        "accuracy": test_metrics["accuracy"],
        "balanced_accuracy": (
            test_metrics[
                "balanced_accuracy"
            ]
        ),
        "drowsy_recall": (
            test_metrics[
                "drowsy_recall"
            ]
        ),
        "specificity": (
            test_metrics[
                "specificity"
            ]
        ),
        "mcc": test_metrics["mcc"],
        "auc": test_metrics["auc"]
    }

    all_results.append(result)

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    "paper_revision_cnn_final_results.csv",
    index=False
)


print()
print("=" * 70)
print("FINAL CNN-LSTM LODO RESULTS")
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


print()
print("Per-driver results:")
print(
    results_df.to_string(
        index=False
    )
)

print()
print("Saved:")
print(
    "paper_revision_cnn_final_results.csv"
)

print(
    "paper_cnn_final_driver_*.pth"
)