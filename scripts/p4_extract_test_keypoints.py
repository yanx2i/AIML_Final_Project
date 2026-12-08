
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm


# ==========================================
# 1. PATH SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"

CLASSES = ["jumping", "lunge", "walking"]
NUM_LANDMARKS = 33

TEST_KEYPOINT_DIR.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose


# ==========================================
# 2. EXTRACT WORLD LANDMARKS
# ==========================================

def extract_video(video_path, output_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {video_path}")

    world_rows = []

    processed_frames = 0
    detected_frames = 0

    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:

        with tqdm(total=total_frames, desc=video_path.name) as pbar:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_id = processed_frames
                processed_frames += 1

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                result = pose_model.process(rgb)

                # Match the training extraction condition.
                if (
                    result.pose_world_landmarks
                    and result.pose_landmarks
                ):

                    landmarks = result.pose_world_landmarks.landmark

                    if len(landmarks) == NUM_LANDMARKS:

                        detected_frames += 1

                        for landmark_id, lm in enumerate(landmarks):

                            world_rows.append({
                                "frame": frame_id,
                                "landmark": landmark_id,
                                "x": lm.x,
                                "y": -lm.y,
                                "z": lm.z,
                                "visibility": lm.visibility,
                            })

                pbar.update(1)

    finally:

        cap.release()
        pose_model.close()

    if not world_rows:
        raise RuntimeError(
            f"No pose landmarks detected in {video_path.name}"
        )

    df = pd.DataFrame(
        world_rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output_path,
        data=df.to_numpy()
    )

    detection_rate = (
        detected_frames / processed_frames * 100
        if processed_frames else 0
    )

    duration = processed_frames / fps if fps else 0

    print(f"\n{video_path.name}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Duration: {duration:.2f}s")
    print(f"  Processed frames: {processed_frames}")
    print(f"  Detected frames: {detected_frames}")
    print(f"  Detection rate: {detection_rate:.1f}%")
    print(f"  World landmarks: {df.shape}")
    print(f"  Saved: {output_path}")

    return detected_frames, detection_rate


# ==========================================
# 3. MAIN
# ==========================================

def main():

    print("=" * 60)
    print("TEST VIDEO WORLD KEYPOINT EXTRACTION")
    print("=" * 60)

    print(f"Input: {TEST_VIDEO_DIR}")
    print(f"Output: {TEST_KEYPOINT_DIR}")

    # Check all videos first.
    missing = []

    for class_name in CLASSES:

        video_path = TEST_VIDEO_DIR / f"{class_name}.mp4"

        if not video_path.exists():
            missing.append(str(video_path))

    if missing:

        raise FileNotFoundError(
            "Missing test videos:\n" + "\n".join(missing)
        )

    failed = []

    for class_name in CLASSES:

        video_path = TEST_VIDEO_DIR / f"{class_name}.mp4"

        output_path = (
            TEST_KEYPOINT_DIR / f"{class_name}.npz"
        )

        print("\n" + "=" * 60)
        print(f"Class: {class_name}")
        print(f"Video: {video_path.name}")
        print("=" * 60)

        try:

            extract_video(
                video_path,
                output_path
            )

        except Exception as exc:

            failed.append((class_name, str(exc)))

            print(f"ERROR [{class_name}]: {exc}")

    print("\n" + "=" * 60)
    print("EXTRACTION FINISHED")
    print("=" * 60)

    if failed:

        print("Failed videos:")

        for class_name, message in failed:
            print(f"{class_name}: {message}")

        raise RuntimeError(
            "Some test videos could not be processed."
        )

    print("All three test keypoint files were created successfully.")


if __name__ == "__main__":
    main()
