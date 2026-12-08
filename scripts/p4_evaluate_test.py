
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ==========================================
# 1. PATH SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

KEYPOINT_DIR = ROOT / "data" / "test_keypoints"

CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "best_mlp_v3.pth"
)

RESULT_DIR = ROOT / "results" / "test_v3"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["jumping", "lunge", "walking"]

LABEL_TO_ID = {
    name: idx
    for idx, name in enumerate(CLASSES)
}

ID_TO_LABEL = {
    idx: name
    for name, idx in LABEL_TO_ID.items()
}

SEQ_LENGTH = 30
STRIDE = 15

NUM_LANDMARKS = 33
FEATURES_PER_FRAME = 99


# ==========================================
# 2. MODEL
# ==========================================

class ActionMLP(nn.Module):

    def __init__(
        self,
        input_size=SEQ_LENGTH * FEATURES_PER_FRAME,
        num_classes=3
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Flatten(),

            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)

        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 3. LOAD WORLD KEYPOINTS
# ==========================================

def load_world_motion(npz_path):

    with np.load(
        npz_path,
        allow_pickle=False
    ) as archive:

        if "data" not in archive:
            raise ValueError(
                f"'data' array not found: {npz_path.name}"
            )

        raw = archive["data"]

    if raw.ndim != 2 or raw.shape[1] != 6:

        raise ValueError(
            f"Expected World data with 6 columns, got {raw.shape}"
        )

    df = pd.DataFrame(
        raw,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    motion_frames = []
    frame_ids = []

    for frame_id in sorted(
        df["frame"].astype(int).unique()
    ):

        group = df[
            df["frame"].astype(int) == frame_id
        ].sort_values("landmark")

        if len(group) != NUM_LANDMARKS:
            continue

        landmark_ids = group["landmark"].to_numpy(
            dtype=int
        )

        if not np.array_equal(
            landmark_ids,
            np.arange(NUM_LANDMARKS)
        ):
            continue

        xyz = group[
            ["x", "y", "z"]
        ].to_numpy(dtype=np.float32)

        if not np.isfinite(xyz).all():
            continue

        motion_frames.append(xyz)
        frame_ids.append(int(frame_id))

    if not motion_frames:

        raise ValueError(
            f"No valid complete World frames in {npz_path.name}"
        )

    return (
        np.asarray(motion_frames, dtype=np.float32),
        np.asarray(frame_ids, dtype=np.int64)
    )


# ==========================================
# 4. CREATE SEQUENCES
# ==========================================

def make_sequences(motion, frame_ids):

    sequences = []
    spans = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE
    ):

        end = start + SEQ_LENGTH

        window_ids = frame_ids[start:end]

        # Do not bridge missing-frame gaps.
        if not np.all(np.diff(window_ids) == 1):
            continue

        sequence = motion[start:end].reshape(
            SEQ_LENGTH,
            FEATURES_PER_FRAME
        )

        sequences.append(sequence)

        spans.append((
            int(window_ids[0]),
            int(window_ids[-1])
        ))

    if not sequences:

        return (
            np.empty(
                (0, SEQ_LENGTH, FEATURES_PER_FRAME),
                dtype=np.float32
            ),
            []
        )

    return (
        np.asarray(sequences, dtype=np.float32),
        spans
    )


# ==========================================
# 5. EVALUATION
# ==========================================

def main():

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {CHECKPOINT_PATH}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load trained v3 model.
    model = ActionMLP().to(device)

    state = torch.load(
        CHECKPOINT_PATH,
        map_location=device
    )

    model.load_state_dict(state)
    model.eval()

    print("Loaded model:", CHECKPOINT_PATH.name)

    all_rows = []
    all_true = []
    all_pred = []

    # Evaluate each test video.
    for class_name in CLASSES:

        npz_path = (
            KEYPOINT_DIR / f"{class_name}.npz"
        )

        if not npz_path.exists():

            raise FileNotFoundError(
                f"Test keypoints not found: {npz_path}"
            )

        motion, frame_ids = load_world_motion(
            npz_path
        )

        X, spans = make_sequences(
            motion,
            frame_ids
        )

        if len(X) == 0:

            raise ValueError(
                f"{class_name}: no valid 30-frame sequence. "
                "Check video length and pose detection rate."
            )

        inputs = torch.tensor(
            X,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():

            probabilities = torch.softmax(
                model(inputs),
                dim=1
            ).cpu().numpy()

        predictions = probabilities.argmax(axis=1)

        true_id = LABEL_TO_ID[class_name]

        for sequence_idx, (
            pred_id,
            prob,
            span
        ) in enumerate(zip(
            predictions,
            probabilities,
            spans
        )):

            confidence = float(prob[pred_id])

            is_correct = int(pred_id == true_id)

            all_rows.append({

                "Video": class_name,

                "Sequence": sequence_idx,

                "Start Frame": span[0],

                "End Frame": span[1],

                "True Label": class_name,

                "Predicted Label": ID_TO_LABEL[
                    int(pred_id)
                ],

                "Correct": bool(is_correct),

                "Confidence": confidence

            })

            all_true.append(true_id)
            all_pred.append(int(pred_id))

        correct = int(
            np.sum(predictions == true_id)
        )

        print(f"\n{class_name}: {correct}/{len(predictions)} sequences correct")

        print(f"  Valid World frames: {len(motion)}")
        print(f"  Test sequences: {len(X)}")

    # ======================================
    # 6. SAVE PREDICTIONS
    # ======================================

    predictions_path = (
        RESULT_DIR / "test_predictions.csv"
    )

    pd.DataFrame(all_rows).to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig"
    )

    # ======================================
    # 7. CONFUSION MATRIX
    # ======================================

    matrix = np.zeros(
        (len(CLASSES), len(CLASSES)),
        dtype=int
    )

    for true_id, pred_id in zip(
        all_true,
        all_pred
    ):

        matrix[true_id, pred_id] += 1

    matrix_path = (
        RESULT_DIR / "confusion_matrix_test.csv"
    )

    pd.DataFrame(
        matrix,
        index=CLASSES,
        columns=CLASSES
    ).to_csv(
        matrix_path,
        encoding="utf-8-sig"
    )

    # Plot confusion matrix.
    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    ax.set_title("V3 Test Confusion Matrix")

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks(
        range(len(CLASSES)),
        CLASSES,
        rotation=25
    )

    ax.set_yticks(
        range(len(CLASSES)),
        CLASSES
    )

    threshold = (
        matrix.max() / 2
        if matrix.size
        else 0
    )

    for row in range(matrix.shape[0]):

        for col in range(matrix.shape[1]):

            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row, col] > threshold
                    else "black"
                )
            )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    figure_path = (
        RESULT_DIR / "confusion_matrix_test.png"
    )

    fig.savefig(
        figure_path,
        dpi=200
    )

    plt.close(fig)

    # ======================================
    # 8. FINAL RESULTS
    # ======================================

    total = len(all_true)

    correct_total = int(
        np.sum(
            np.asarray(all_true)
            == np.asarray(all_pred)
        )
    )

    accuracy = (
        correct_total / total
        if total
        else 0.0
    )

    print("\n========== V3 TEST RESULTS ==========")

    print(
        f"Correct sequences: {correct_total}/{total}"
    )

    print(
        f"Sequence-level accuracy: "
        f"{accuracy:.4f} ({accuracy * 100:.2f}%)"
    )

    print(
        "\nConfusion Matrix "
        "(rows=actual, columns=predicted):"
    )

    print(matrix)

    print("\nSaved files:")

    print(predictions_path)
    print(matrix_path)
    print(figure_path)

    print(
        "\nIMPORTANT: These are sequence-level results "
        "from only one test video per class."
    )

    print(
        "Overlapping 30-frame windows are not "
        "independent videos or participants."
    )


if __name__ == "__main__":
    main()
