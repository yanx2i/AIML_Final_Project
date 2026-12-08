
# scripts/p4_evaluate_v3.py

from pathlib import Path
import sys
import json
import csv

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

# v3 paths
DATA_DIR = ROOT / "data" / "dataset_v3"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results" / "v3"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Import the same model used for v3 training
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp_v3 import ActionMLP


def main():

    # ----------------------------------
    # 1. Device
    # ----------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # ----------------------------------
    # 2. Load labels
    # ----------------------------------

    with open(
        DATA_DIR / "labels.json",
        "r",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    id_to_label = {
        value: key for key, value in labels.items()
    }

    class_names = [
        id_to_label[i]
        for i in range(len(id_to_label))
    ]

    num_classes = len(class_names)

    print("\nClasses:", class_names)

    # ----------------------------------
    # 3. Load validation data
    # ----------------------------------

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    print("\nValidation Data:", X_val.shape)
    print("Validation Labels:", y_val.shape)

    assert X_val.shape[1:] == (30, 99), (
        f"Expected input shape (N, 30, 99), "
        f"but got {X_val.shape}"
    )

    # ----------------------------------
    # 4. Load v3 model
    # ----------------------------------

    model = ActionMLP(
        input_size=30 * 99,
        num_classes=num_classes
    ).to(device)

    checkpoint_path = (
        MODEL_DIR / "best_mlp_v3.pth"
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("\nModel loaded:", checkpoint_path.name)

    # ----------------------------------
    # 5. Predict
    # ----------------------------------

    X_tensor = torch.tensor(
        X_val,
        dtype=torch.float32
    ).to(device)

    y_true = y_val.astype(np.int64)

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        logits = model(X_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = logits.argmax(
            dim=1
        ).cpu().numpy()

        val_loss = criterion(
            logits,
            torch.tensor(
                y_true,
                dtype=torch.long
            ).to(device)
        ).item()

    accuracy = np.mean(
        predictions == y_true
    )

    # ----------------------------------
    # 6. Confusion Matrix
    # ----------------------------------

    cm = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    for true, pred in zip(y_true, predictions):
        cm[true, pred] += 1

    print("\nConfusion Matrix")
    print("Rows: Actual | Columns: Predicted")
    print(cm)

    print("\nV3 Validation Results")
    print(f"Loss: {val_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"Correct predictions: "
        f"{np.sum(predictions == y_true)}/{len(y_true)}"
    )

    # ----------------------------------
    # 7. Per-class metrics
    # ----------------------------------

    print("\nClass-wise Results")

    for i, name in enumerate(class_names):

        true_positive = cm[i, i]
        actual_total = cm[i, :].sum()
        predicted_total = cm[:, i].sum()

        recall = (
            true_positive / actual_total
            if actual_total > 0 else 0
        )

        precision = (
            true_positive / predicted_total
            if predicted_total > 0 else 0
        )

        print(
            f"{name:10s} | "
            f"Precision: {precision:.3f} | "
            f"Recall: {recall:.3f}"
        )

    # ----------------------------------
    # 8. Save Confusion Matrix
    # ----------------------------------

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="V3 Validation Confusion Matrix"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=30,
        ha="right"
    )

    threshold = cm.max() / 2 if cm.max() > 0 else 0

    for i in range(num_classes):
        for j in range(num_classes):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    fig.tight_layout()

    cm_path = RESULT_DIR / "confusion_matrix_val.png"

    fig.savefig(
        cm_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ----------------------------------
    # 9. Save numerical results
    # ----------------------------------

    csv_path = RESULT_DIR / "confusion_matrix_val.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            ["True / Predicted"] + class_names
        )

        for name, row in zip(class_names, cm):
            writer.writerow([name] + row.tolist())

    prediction_path = (
        RESULT_DIR / "validation_predictions.csv"
    )

    with open(
        prediction_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Sequence",
            "True Label",
            "Predicted Label",
            "Correct",
            "Confidence"
        ])

        for i, (true, pred) in enumerate(
            zip(y_true, predictions)
        ):

            writer.writerow([
                i,
                id_to_label[int(true)],
                id_to_label[int(pred)],
                bool(true == pred),
                float(probabilities[i, pred].item())
            ])

    print("\nSaved Results:")
    print(cm_path)
    print(csv_path)
    print(prediction_path)


if __name__ == "__main__":
    main()
