
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp


# =========================================================
# 1. PATH SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

VIDEO_DIR = ROOT / "data" / "test_videos"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp_v3.pth"

OUTPUT_DIR = ROOT / "results" / "demo_v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_NAMES = [
    "jumping",
    "lunge",
    "walking"
]

# v3 model settings
SEQ_LENGTH = 30
STRIDE = 15
NUM_LANDMARKS = 33
FEATURES_PER_FRAME = 99

CLASSES = [
    "jumping",
    "lunge",
    "walking"
]

# Preview window
SHOW_PREVIEW = True

# Output video settings
OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720


# =========================================================
# 2. MODEL DEFINITION (SAME AS P3 V3)
# =========================================================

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


# =========================================================
# 3. LOAD MODEL
# =========================================================

def load_model(device):

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = ActionMLP().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("V3 model loaded successfully.")
    print("Model:", MODEL_PATH)

    return model


# =========================================================
# 4. VIDEO DISPLAY HELPER
# =========================================================

def resize_for_output(frame):

    h, w = frame.shape[:2]

    scale = min(
        OUTPUT_WIDTH / w,
        OUTPUT_HEIGHT / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        frame,
        (new_w, new_h)
    )

    canvas = np.zeros(
        (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3),
        dtype=np.uint8
    )

    x = (OUTPUT_WIDTH - new_w) // 2
    y = (OUTPUT_HEIGHT - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas


def draw_overlay(
    frame,
    clip_name,
    prediction,
    confidence,
    detected
):

    output = resize_for_output(frame)

    # Header background
    cv2.rectangle(
        output,
        (0, 0),
        (OUTPUT_WIDTH, 125),
        (25, 30, 40),
        -1
    )

    # Clip name
    cv2.putText(
        output,
        f"INPUT CLIP: {clip_name.upper()}",
        (35, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (220, 220, 220),
        2
    )

    # Prediction
    if not detected:

        prediction_text = "DETECTING POSE..."

        color = (180, 180, 180)

    elif prediction is None:

        prediction_text = "COLLECTING FRAMES..."

        color = (180, 180, 180)

    else:

        prediction_text = (
            f"PREDICTION: {prediction.upper()}"
        )

        color = (70, 220, 130)

    cv2.putText(
        output,
        prediction_text,
        (35, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        color,
        3
    )

    # Confidence
    if prediction is not None:

        cv2.putText(
            output,
            f"Confidence: {confidence * 100:.1f}%",
            (900, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (240, 240, 240),
            2
        )

    return output


# =========================================================
# 5. PROCESS ONE VIDEO
# =========================================================

def process_video(
    video_name,
    model,
    device,
    pose_model,
    drawing_utils,
    drawing_styles,
    pose_connections
):

    video_path = VIDEO_DIR / f"{video_name}.mp4"

    if not video_path.exists():

        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    output_path = (
        OUTPUT_DIR / f"{video_name}_demo.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            f"Cannot create output video: {output_path}"
        )

    # Keep the latest 30 consecutive World Landmark frames
    frame_buffer = deque(maxlen=SEQ_LENGTH)

    last_prediction = None
    last_confidence = 0.0

    detected_frames = 0
    total_frames = 0
    inference_count = 0

    print("\n" + "=" * 60)
    print(f"DEMO: {video_name.upper()}")
    print("=" * 60)

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            total_frames += 1

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = pose_model.process(rgb)

            pose_detected = False

            # --------------------------------------
            # WORLD LANDMARK EXTRACTION
            # --------------------------------------

            if (
                result.pose_world_landmarks
                and result.pose_landmarks
            ):

                landmarks = (
                    result.pose_world_landmarks.landmark
                )

                if len(landmarks) == NUM_LANDMARKS:

                    world_xyz = np.asarray(
                        [
                            [
                                lm.x,
                                -lm.y,
                                lm.z
                            ]
                            for lm in landmarks
                        ],
                        dtype=np.float32
                    )

                    if np.isfinite(world_xyz).all():

                        pose_detected = True
                        detected_frames += 1

                        frame_buffer.append(
                            world_xyz
                        )

                        # ----------------------------------
                        # DRAW POSE SKELETON
                        # ----------------------------------

                        drawing_utils.draw_landmarks(
                            frame,
                            result.pose_landmarks,
                            pose_connections,
                            landmark_drawing_spec=(
                                drawing_styles
                                .get_default_pose_landmarks_style()
                            )
                        )

                        # ----------------------------------
                        # MODEL PREDICTION
                        # ----------------------------------

                        if len(frame_buffer) == SEQ_LENGTH:

                            # First prediction after 30 frames.
                            # Then update every 15 frames.
                            if (
                                inference_count == 0
                                or (
                                    total_frames
                                    - last_inference_frame
                                    >= STRIDE
                                )
                            ):

                                sequence = np.asarray(
                                    frame_buffer,
                                    dtype=np.float32
                                ).reshape(
                                    1,
                                    SEQ_LENGTH,
                                    FEATURES_PER_FRAME
                                )

                                input_tensor = torch.tensor(
                                    sequence,
                                    dtype=torch.float32,
                                    device=device
                                )

                                with torch.no_grad():

                                    logits = model(input_tensor)

                                    probabilities = torch.softmax(
                                        logits,
                                        dim=1
                                    )[0]

                                predicted_id = int(
                                    torch.argmax(probabilities).item()
                                )

                                last_prediction = (
                                    CLASSES[predicted_id]
                                )

                                last_confidence = float(
                                    probabilities[predicted_id].item()
                                )

                                inference_count += 1
                                last_inference_frame = total_frames

            # --------------------------------------
            # RESET WHEN POSE IS LOST
            # --------------------------------------

            if not pose_detected:

                frame_buffer.clear()

                last_prediction = None
                last_confidence = 0.0

                inference_count = 0

            # --------------------------------------
            # DRAW PREDICTION OVERLAY
            # --------------------------------------

            display_frame = draw_overlay(
                frame,
                video_name,
                last_prediction,
                last_confidence,
                pose_detected
            )

            writer.write(display_frame)

            if SHOW_PREVIEW:

                cv2.imshow(
                    "V3 Human Action Recognition Demo",
                    display_frame
                )

                # Press Q to stop preview
                if cv2.waitKey(1) & 0xFF == ord("q"):

                    print("Preview stopped by user.")

                    break

    finally:

        cap.release()
        writer.release()

    print("\nVideo processing completed.")

    print(f"Total frames: {total_frames}")
    print(f"Detected frames: {detected_frames}")

    detection_rate = (
        detected_frames / total_frames * 100
        if total_frames > 0 else 0
    )

    print(f"Pose detection rate: {detection_rate:.1f}%")
    print(f"Model predictions: {inference_count}")
    print(f"Saved video: {output_path}")


# =========================================================
# 6. MAIN
# =========================================================

def main():

    print("=" * 60)
    print("HUMAN ACTION RECOGNITION - V3 DEMO")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model = load_model(device)

    mp_pose = mp.solutions.pose

    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose_model:

        for video_name in VIDEO_NAMES:

            process_video(
                video_name,
                model,
                device,
                pose_model,
                mp_drawing,
                mp_styles,
                mp_pose.POSE_CONNECTIONS
            )

    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print("ALL DEMO VIDEOS COMPLETED")
    print("=" * 60)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
