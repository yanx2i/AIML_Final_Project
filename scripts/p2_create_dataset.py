
# scripts/p2_create_dataset.py

from pathlib import Path
import json

import pandas as pd
import numpy as np


# =========================================================
# 1. PATH SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "raw_keypoints_v2"

# Keep the original Baseline dataset unchanged
OUTPUT_DIR = ROOT / "data" / "dataset_v2"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

NUM_LANDMARKS = 33
WORLD_FEATURES = 3
IMAGE_FEATURES = 2
TOTAL_FEATURES = WORLD_FEATURES + IMAGE_FEATURES

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD WORLD + IMAGE LANDMARKS
# =========================================================

def load_raw_keypoints(path):

    if path.suffix != ".npz":
        raise ValueError(
            f"World + Image Landmark NPZ required: {path.name}"
        )

    with np.load(path, allow_pickle=False) as archive:

        if "data" not in archive or "image_data" not in archive:
            raise ValueError(
                f"{path.name} does not contain both "
                "'data' and 'image_data'. "
                "Please rerun P1 first."
            )

        world_data = archive["data"]
        image_data = archive["image_data"]

    world_columns = [
        "frame", "landmark", "x", "y", "z", "visibility"
    ]

    image_columns = [
        "frame", "landmark", "x", "y", "visibility"
    ]

    world_df = pd.DataFrame(
        world_data,
        columns=world_columns
    )

    image_df = pd.DataFrame(
        image_data,
        columns=image_columns
    )

    if world_df.empty or image_df.empty:
        raise ValueError(
            f"Empty landmark data: {path.name}"
        )

    motion_frames = []
    original_frame_ids = []

    # Use only frames detected in both coordinate systems
    world_frames = set(world_df["frame"].astype(int))
    image_frames = set(image_df["frame"].astype(int))

    common_frames = sorted(world_frames & image_frames)

    for frame_id in common_frames:

        world_group = (
            world_df[world_df["frame"] == frame_id]
            .sort_values("landmark")
        )

        image_group = (
            image_df[image_df["frame"] == frame_id]
            .sort_values("landmark")
        )

        # Every frame must contain all 33 landmarks
        if len(world_group) != NUM_LANDMARKS:
            continue

        if len(image_group) != NUM_LANDMARKS:
            continue

        world_ids = world_group["landmark"].to_numpy()
        image_ids = image_group["landmark"].to_numpy()

        expected_ids = np.arange(NUM_LANDMARKS)

        if not np.array_equal(world_ids, expected_ids):
            continue

        if not np.array_equal(image_ids, expected_ids):
            continue

        world_xyz = world_group[
            ["x", "y", "z"]
        ].to_numpy(dtype=np.float32)

        image_xy = image_group[
            ["x", "y"]
        ].to_numpy(dtype=np.float32)

        # (33, 3) + (33, 2) = (33, 5)
        combined = np.concatenate(
            [world_xyz, image_xy],
            axis=1
        )

        motion_frames.append(combined)
        original_frame_ids.append(int(frame_id))

    if not motion_frames:
        raise ValueError(
            f"No valid paired frames found: {path.name}"
        )

    motion = np.asarray(
        motion_frames,
        dtype=np.float32
    )

    if not np.isfinite(motion).all():
        raise ValueError(
            f"Motion contains NaN or Inf: {path.name}"
        )

    return motion, np.asarray(original_frame_ids)


# =========================================================
# 3. CREATE SEQUENCES
# =========================================================

def create_sequences(motion, frame_ids):

    """
    Input:
        motion: (T, 33, 5)

    Output:
        sequences: (N, 30, 165)
        spans: original start/end frame for each sequence
    """

    expected_shape = (
        NUM_LANDMARKS,
        TOTAL_FEATURES
    )

    if motion.ndim != 3 or motion.shape[1:] != expected_shape:
        raise ValueError(
            f"Invalid motion shape: {motion.shape}"
        )

    if len(motion) != len(frame_ids):
        raise ValueError("Frame ID count mismatch.")

    sequences = []
    spans = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE
    ):

        end = start + SEQ_LENGTH

        frame_window = frame_ids[start:end]

        # Do not create sequences across missing-frame gaps
        if not np.all(np.diff(frame_window) == 1):
            continue

        clip = motion[start:end]

        sequences.append(
            clip.reshape(SEQ_LENGTH, TOTAL_FEATURES * NUM_LANDMARKS)
        )

        spans.append(
            (
                int(frame_window[0]),
                int(frame_window[-1])
            )
        )

    return sequences, spans


# =========================================================
# 4. SPLIT BY ORIGINAL VIDEO
# =========================================================

def split_video_paths(paths, rng):

    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos."
        )

    n_val = max(
        1,
        round(len(paths) * VAL_RATIO)
    )

    n_val = min(
        n_val,
        len(paths) - 1
    )

    return paths[n_val:], paths[:n_val]


# =========================================================
# 5. BUILD DATASET
# =========================================================

def build_dataset():

    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(
            f"No class folders found: {INPUT_DIR}"
        )

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    train_metadata = []
    val_metadata = []

    for class_dir in class_dirs:

        label = labels[class_dir.name]

        paths = sorted(
            class_dir.glob("*.npz")
        )

        train_paths, val_paths = split_video_paths(
            paths,
            rng
        )

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:

            for path in selected_paths:

                motion, frame_ids = load_raw_keypoints(path)

                sequences, spans = create_sequences(
                    motion,
                    frame_ids
                )

                if not sequences:
                    print(
                        f"  Skipped (too short or gaps): {path.name}"
                    )
                    continue

                if split == "train":

                    X_train.extend(sequences)
                    y_train.extend(
                        [label] * len(sequences)
                    )

                    metadata_target = train_metadata

                else:

                    X_val.extend(sequences)
                    y_val.extend(
                        [label] * len(sequences)
                    )

                    metadata_target = val_metadata

                # Save the original video and frame range
                for start_frame, end_frame in spans:

                    metadata_target.append({
                        "class": class_dir.name,
                        "label": label,
                        "source_video": path.stem,
                        "split": split,
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                        "sequence_length": SEQ_LENGTH
                    })

                print(
                    f"  {split}: {path.name} "
                    f"-> {len(sequences)} sequences"
                )

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences."
        )

    X_train = np.asarray(
        X_train,
        dtype=np.float32
    )

    X_val = np.asarray(
        X_val,
        dtype=np.float32
    )

    y_train = np.asarray(
        y_train,
        dtype=np.int64
    )

    y_val = np.asarray(
        y_val,
        dtype=np.int64
    )

    # Save arrays
    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)

    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    # Save labels
    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            labels,
            f,
            indent=2,
            ensure_ascii=False
        )

    # Save sequence metadata
    pd.DataFrame(train_metadata).to_csv(
        OUTPUT_DIR / "train_metadata.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(val_metadata).to_csv(
        OUTPUT_DIR / "val_metadata.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDataset created successfully!")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("Labels:", labels)

    print("\nFeature check:")
    print(f"World features: {WORLD_FEATURES * NUM_LANDMARKS}")
    print(f"Image features: {IMAGE_FEATURES * NUM_LANDMARKS}")
    print(f"Total features: {TOTAL_FEATURES * NUM_LANDMARKS}")


if __name__ == "__main__":
    build_dataset()
