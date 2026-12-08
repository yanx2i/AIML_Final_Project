
# scripts/p1_create_broadjump_keypoints.py

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

from pytubefix import YouTube
from tqdm import tqdm


# =========================================================
# 1. PATH SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

# Separate folders for the new Broad Jump experiment
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos_broadjump"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints_broadjump"
CLIP_DIR = ROOT / "data" / "processed_clips_broadjump"

RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
RAW_KEYPOINT_DIR.mkdir(parents=True, exist_ok=True)
CLIP_DIR.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose


# =========================================================
# 2. STANDING BROAD JUMP VIDEO LIST
# =========================================================

VIDEO_TASKS = [

    # ---------------- JUMPING: STANDING BROAD JUMP ----------------
    {
        "class": "jumping",
        "name": "jumping_01",
        "url": "https://youtu.be/5guYSomZEps",
        "start": "00:35",
        "end": "00:40",
    },
    {
        "class": "jumping",
        "name": "jumping_02",
        "url": "https://youtu.be/7Du1KbwCdUk",
        "start": "00:34",
        "end": "00:38",
    },
    {
        "class": "jumping",
        "name": "jumping_03",
        "url": "https://youtu.be/BiaUluYAjNM",
        "start": "00:21",
        "end": "00:25",
    },
    {
        "class": "jumping",
        "name": "jumping_04",
        "url": "https://youtu.be/S5Dos6DAn40",
        "start": "00:15",
        "end": "00:18",
    },
    {
        "class": "jumping",
        "name": "jumping_05",
        "url": "https://youtu.be/kIKX0uSprvE",
        "start": "00:43",
        "end": "00:47",
    },
]


# =========================================================
# 3. TIME CONVERSION
# =========================================================

def time_to_seconds(time_str):

    minutes, seconds = map(int, time_str.split(":"))

    return minutes * 60 + seconds


# =========================================================
# 4. YOUTUBE DOWNLOAD
# =========================================================

def download_youtube(url, output_path):

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Reuse existing downloaded video
    if output_path.exists():

        print(f"Already downloaded: {output_path.name}")

        return output_path

    yt = YouTube(url)

    stream = yt.streams.filter(
        file_extension="mp4"
    ).first()

    if stream is None:

        raise RuntimeError("No MP4 stream available.")

    stream.download(
        output_path=str(output_path.parent),
        filename=output_path.name
    )

    print(f"Downloaded: {output_path}")

    return output_path


# =========================================================
# 5. VIDEO CLIP + KEYPOINT EXTRACTION
# =========================================================

def extract_3d_keypoints(
    video_path,
    clip_path,
    output_path,
    start_sec,
    end_sec
):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:

        cap.release()

        raise RuntimeError("Invalid video information.")

    # Convert time to original video frame numbers
    start_frame = int(round(start_sec * fps))
    end_frame = int(round(end_sec * fps))

    if start_frame < 0 or end_frame <= start_frame:

        cap.release()

        raise ValueError("Invalid start/end time.")

    if start_frame >= total_frames:

        cap.release()

        raise ValueError("Start time exceeds video duration.")

    if end_frame > total_frames:

        print("Warning: End time exceeds video duration.")

        end_frame = total_frames

    expected_frames = end_frame - start_frame

    # Move to the beginning of selected segment
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Create output directories
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Video writer for trimmed clip
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(clip_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            f"Cannot create output clip: {clip_path}"
        )

    pose_rows = []
    image_rows = []

    processed_frames = 0

    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    try:

        for original_frame_idx in tqdm(
            range(start_frame, end_frame),
            desc=output_path.stem
        ):

            ret, frame = cap.read()

            if not ret:

                print(
                    f"Warning: Cannot read frame {original_frame_idx}"
                )

                break

            # Save every frame to trimmed MP4
            writer.write(frame)

            processed_frames += 1

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            res = pose_model.process(rgb)

            # Save only frames with both landmark types
            if res.pose_world_landmarks and res.pose_landmarks:

                # World Landmarks: 3D coordinates
                for landmark_idx, lm in enumerate(
                    res.pose_world_landmarks.landmark
                ):

                    pose_rows.append({
                        "frame": original_frame_idx,
                        "landmark": landmark_idx,
                        "x": lm.x,
                        "y": -lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility
                    })

                # Image Landmarks: normalized 2D coordinates
                for landmark_idx, lm in enumerate(
                    res.pose_landmarks.landmark
                ):

                    image_rows.append({
                        "frame": original_frame_idx,
                        "landmark": landmark_idx,
                        "x": lm.x,
                        "y": lm.y,
                        "visibility": lm.visibility
                    })

    finally:

        cap.release()
        writer.release()
        pose_model.close()

    if not pose_rows:

        raise RuntimeError(
            f"No pose landmarks detected: {output_path.name}"
        )

    # Convert to DataFrames
    df = pd.DataFrame(
        pose_rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    image_df = pd.DataFrame(
        image_rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "visibility"
        ]
    )

    # Save World + Image landmarks
    np.savez_compressed(
        output_path,
        data=df.to_numpy(),
        image_data=image_df.to_numpy()
    )

    detected_frames = df["frame"].nunique()

    detection_rate = (
        detected_frames / processed_frames * 100
        if processed_frames > 0 else 0
    )

    actual_clip_duration = processed_frames / fps

    print("\n--- Processing Summary ---")
    print(f"Original video: {video_path.name}")
    print(f"Selected time: {start_sec:.2f}s - {end_sec:.2f}s")
    print(f"Expected frames: {expected_frames}")
    print(f"Processed frames: {processed_frames}")
    print(f"Detected frames: {detected_frames}")
    print(f"Detection rate: {detection_rate:.1f}%")
    print(f"Clip duration: {actual_clip_duration:.2f}s")
    print(f"World landmarks: {df.shape}")
    print(f"Image landmarks: {image_df.shape}")
    print(f"Saved clip: {clip_path}")
    print(f"Saved keypoints: {output_path}")


# =========================================================
# 6. MAIN
# =========================================================

def main():

    print("=" * 60)
    print("STANDING BROAD JUMP KEYPOINT EXTRACTION")
    print("Only the 5 new Jumping videos will be processed.")
    print("Original training data will remain unchanged.")
    print("=" * 60)

    for task in VIDEO_TASKS:

        class_name = task["class"]
        video_name = task["name"]

        start_sec = time_to_seconds(task["start"])
        end_sec = time_to_seconds(task["end"])

        video_path = (
            RAW_VIDEO_DIR
            / class_name
            / f"{video_name}_source.mp4"
        )

        clip_path = (
            CLIP_DIR
            / class_name
            / f"{video_name}_clip.mp4"
        )

        keypoint_path = (
            RAW_KEYPOINT_DIR
            / class_name
            / f"{video_name}.npz"
        )

        print("\n" + "=" * 60)
        print(f"Class: {class_name} (Standing Broad Jump)")
        print(f"Video: {video_name}")
        print(f"Time: {task['start']} - {task['end']}")

        try:

            downloaded_path = download_youtube(
                task["url"],
                video_path
            )

            extract_3d_keypoints(
                downloaded_path,
                clip_path,
                keypoint_path,
                start_sec,
                end_sec
            )

        except Exception as e:

            print(f"ERROR [{video_name}]: {e}")

            continue

    print("\nAll standing broad jump video tasks finished.")


if __name__ == "__main__":

    main()
