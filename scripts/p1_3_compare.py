
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. File paths and landmark settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

BASE = "Chair_squats_for_beginners"

RAW_PATH = DATA_DIR / f"{BASE}_raw.npy"
TARGET_PATH = DATA_DIR / f"{BASE}_target.npy"

LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_FOOT = 31
RIGHT_FOOT = 32

CONNECTIONS = [
    (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(25,27),(27,29),(29,31),(27,31),
    (24,26),(26,28),(28,30),(30,32),(28,32)
]


# ==========================================
# 2. Graph functions
# ==========================================

def save_line(frames, raw_values, processed_values,
              title, ylabel, path):

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(frames, raw_values,
            label="Raw", linewidth=1.2)

    ax.plot(frames, processed_values,
            label="Post-processed", linewidth=1.2)

    ax.set_title(title)
    ax.set_xlabel("Frame")
    ax.set_ylabel(ylabel)

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def padded_limits(values):

    lo = float(np.min(values))
    hi = float(np.max(values))

    pad = max((hi - lo) * 0.08, 0.01)

    return lo - pad, hi + pad


def draw_pose(ax, pose, title, limits):

    for a, b in CONNECTIONS:

        ax.plot(
            [pose[a, 0], pose[b, 0]],
            [pose[a, 2], pose[b, 2]],
            [pose[a, 1], pose[b, 1]],
            linewidth=1.5
        )

    ax.scatter(
        pose[:, 0],
        pose[:, 2],
        pose[:, 1],
        s=9
    )

    (xmin, xmax), (zmin, zmax), (ymin, ymax) = limits

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_zlim(ymin, ymax)

    ax.set_xlabel("X")
    ax.set_ylabel("Depth (Z)")
    ax.set_zlabel("Height (Y)")

    ax.set_title(title)
    ax.view_init(elev=14, azim=-70)


# ==========================================
# 3. Main analysis
# ==========================================

def main():

    # Load data
    raw = np.load(RAW_PATH).astype(float)
    target = np.load(TARGET_PATH).astype(float)

    if raw.shape != target.shape:
        raise ValueError("Raw and processed shapes do not match.")

    if raw.ndim != 3 or raw.shape[1] < 33 or raw.shape[2] != 3:
        raise ValueError(f"Unexpected data shape: {raw.shape}")

    if not np.isfinite(raw).all() or not np.isfinite(target).all():
        raise ValueError("Data contains NaN or infinite values.")

    n_frames, n_landmarks, _ = raw.shape
    frames = np.arange(n_frames)

    print("Raw shape:", raw.shape)
    print("Processed shape:", target.shape)


    # ======================================
    # 4. Foot baseline analysis
    # ======================================

    raw_foot = np.min(
        raw[:, [LEFT_FOOT, RIGHT_FOOT], 1],
        axis=1
    )

    processed_foot = np.min(
        target[:, [LEFT_FOOT, RIGHT_FOOT], 1],
        axis=1
    )


    # ======================================
    # 5. Pelvis-to-foot relative height
    # ======================================

    raw_pelvis = np.mean(
        raw[:, [LEFT_HIP, RIGHT_HIP], 1],
        axis=1
    )

    processed_pelvis = np.mean(
        target[:, [LEFT_HIP, RIGHT_HIP], 1],
        axis=1
    )

    raw_relative = raw_pelvis - raw_foot

    processed_relative = (
        processed_pelvis - processed_foot
    )

    relative_error = processed_relative - raw_relative


    # ======================================
    # 6. Coordinate change analysis
    # ======================================

    delta = target - raw

    axis_mean_abs = np.mean(
        np.abs(delta),
        axis=(0, 1)
    )

    axis_max_abs = np.max(
        np.abs(delta),
        axis=(0, 1)
    )


    # Check negative coordinates before clipping
    y_before_clamp = raw[:, :, 1] - raw_foot[:, None]

    negative_before_clamp = int(
        np.sum(y_before_clamp < 0)
    )

    processed_y_zeros = int(
        np.sum(np.isclose(target[:, :, 1], 0.0))
    )


    # ======================================
    # 7. Motion statistics
    # ======================================

    def stats(values):

        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "range": float(np.max(values) - np.min(values))
        }

    raw_stats = stats(raw_relative)
    processed_stats = stats(processed_relative)

    if (
        np.std(raw_relative) > 1e-12
        and np.std(processed_relative) > 1e-12
    ):

        correlation = float(
            np.corrcoef(
                raw_relative,
                processed_relative
            )[0, 1]
        )

    else:
        correlation = float("nan")

    relative_mae = float(
        np.mean(np.abs(relative_error))
    )

    relative_max_error = float(
        np.max(np.abs(relative_error))
    )


    # Select representative frames
    upright_frame = int(np.argmax(raw_relative))
    deepest_frame = int(np.argmin(raw_relative))


    # ======================================
    # 8. Save frame-by-frame CSV
    # ======================================

    frame_data = pd.DataFrame({

        "frame": frames,

        "raw_foot_baseline": raw_foot,

        "processed_foot_baseline": processed_foot,

        "raw_pelvis_to_foot_height": raw_relative,

        "processed_pelvis_to_foot_height": processed_relative,

        "relative_height_difference": relative_error

    })

    frame_data.to_csv(
        DATA_DIR / f"{BASE}_frame_by_frame_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )


    # ======================================
    # 9. Save per-landmark coordinate changes
    # ======================================

    landmark_data = []

    for landmark in range(n_landmarks):

        landmark_data.append({

            "landmark": landmark,

            "mean_abs_X_change": np.mean(
                np.abs(delta[:, landmark, 0])
            ),

            "mean_abs_Y_change": np.mean(
                np.abs(delta[:, landmark, 1])
            ),

            "mean_abs_Z_change": np.mean(
                np.abs(delta[:, landmark, 2])
            ),

            "max_3D_displacement": np.max(
                np.linalg.norm(
                    delta[:, landmark, :],
                    axis=1
                )
            )

        })

    pd.DataFrame(landmark_data).to_csv(
        DATA_DIR / f"{BASE}_per_landmark_changes.csv",
        index=False,
        encoding="utf-8-sig"
    )


    # ======================================
    # 10. Save summary metrics
    # ======================================

    summary = [

        ("frame_count", n_frames),
        ("landmark_count", n_landmarks),

        ("raw_foot_baseline_mean", np.mean(raw_foot)),
        ("raw_foot_baseline_std", np.std(raw_foot)),

        ("processed_foot_baseline_mean", np.mean(processed_foot)),
        ("processed_foot_baseline_std", np.std(processed_foot)),

        ("raw_pelvis_foot_height_mean", raw_stats["mean"]),
        ("processed_pelvis_foot_height_mean", processed_stats["mean"]),

        ("raw_pelvis_foot_height_std", raw_stats["std"]),
        ("processed_pelvis_foot_height_std", processed_stats["std"]),

        ("raw_pelvis_foot_height_range", raw_stats["range"]),
        ("processed_pelvis_foot_height_range", processed_stats["range"]),

        ("relative_height_MAE", relative_mae),
        ("relative_height_max_abs_error", relative_max_error),

        ("relative_height_correlation", correlation),

        ("mean_abs_X_change", axis_mean_abs[0]),
        ("mean_abs_Y_change", axis_mean_abs[1]),
        ("mean_abs_Z_change", axis_mean_abs[2]),

        ("max_abs_X_change", axis_max_abs[0]),
        ("max_abs_Y_change", axis_max_abs[1]),
        ("max_abs_Z_change", axis_max_abs[2]),

        ("negative_Y_before_clamp_count", negative_before_clamp),
        ("zero_Y_after_processing_count", processed_y_zeros),

        ("most_upright_frame", upright_frame),
        ("deepest_squat_frame", deepest_frame)

    ]

    pd.DataFrame(
        summary,
        columns=["metric", "value"]
    ).to_csv(
        DATA_DIR / f"{BASE}_detailed_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )


    # ======================================
    # 11. Graph 1: Foot baseline
    # ======================================

    save_line(
        frames,
        raw_foot,
        processed_foot,

        "Foot Ground Baseline Comparison",
        "Y Coordinate",

        DATA_DIR / f"{BASE}_foot_baseline_comparison.png"
    )


    # ======================================
    # 12. Graph 2: Relative pelvis height
    # ======================================

    save_line(
        frames,
        raw_relative,
        processed_relative,

        "Pelvis-to-Foot Relative Height",
        "Relative Y Height",

        DATA_DIR / f"{BASE}_relative_height_comparison.png"
    )


    # ======================================
    # 13. Graph 3: XYZ coordinate changes
    # ======================================

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["X", "Y", "Z"],
        axis_mean_abs
    )

    ax.set_title("Mean Absolute Coordinate Change")
    ax.set_xlabel("Coordinate Axis")
    ax.set_ylabel("Mean Absolute Change")

    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, axis_mean_abs):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.5f}",
            ha="center",
            va="bottom"
        )

    fig.tight_layout()

    fig.savefig(
        DATA_DIR / f"{BASE}_coordinate_changes.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


    # ======================================
    # 14. Graph 4: 3D skeleton comparison
    # ======================================

    selected = [upright_frame, deepest_frame]

    points = np.concatenate([
        raw[selected].reshape(-1, 3),
        target[selected].reshape(-1, 3)
    ], axis=0)

    limits = (
        padded_limits(points[:, 0]),
        padded_limits(points[:, 2]),
        padded_limits(points[:, 1])
    )

    fig = plt.figure(figsize=(14, 10))

    panels = [

        (
            raw[upright_frame],
            f"RAW - Upright (frame {upright_frame})"
        ),

        (
            target[upright_frame],
            f"PROCESSED - Upright (frame {upright_frame})"
        ),

        (
            raw[deepest_frame],
            f"RAW - Deepest Squat (frame {deepest_frame})"
        ),

        (
            target[deepest_frame],
            f"PROCESSED - Deepest Squat (frame {deepest_frame})"
        )

    ]

    for i, (pose, title) in enumerate(panels, start=1):

        ax = fig.add_subplot(
            2, 2, i,
            projection="3d"
        )

        draw_pose(
            ax,
            pose,
            title,
            limits
        )

    fig.suptitle(
        "3D Pose Comparison at Selected Motion Phases",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        DATA_DIR / f"{BASE}_skeleton_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


    # ======================================
    # 15. Print results
    # ======================================

    print("\n========== DETAILED COMPARISON ==========")

    print(f"Frames / Landmarks: {n_frames} / {n_landmarks}")

    print(f"Raw foot baseline std: {np.std(raw_foot):.6f}")

    print(
        f"Processed foot baseline std: "
        f"{np.std(processed_foot):.6f}"
    )

    print(
        f"Raw pelvis-foot range: "
        f"{raw_stats['range']:.6f}"
    )

    print(
        f"Processed pelvis-foot range: "
        f"{processed_stats['range']:.6f}"
    )

    print(f"Relative height MAE: {relative_mae:.8f}")

    print(f"Relative height correlation: {correlation:.6f}")

    print(
        f"Mean absolute X/Y/Z change: "
        f"{axis_mean_abs[0]:.6f}, "
        f"{axis_mean_abs[1]:.6f}, "
        f"{axis_mean_abs[2]:.6f}"
    )

    print(f"Negative Y before clamp: {negative_before_clamp}")

    print(f"Zero Y after processing: {processed_y_zeros}")

    print(
        f"Upright / Deepest frame: "
        f"{upright_frame} / {deepest_frame}"
    )

    print("\nAll comparison files saved in:")
    print(DATA_DIR)


if __name__ == "__main__":
    main()
