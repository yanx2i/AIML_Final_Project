# Human Action Recognition using MediaPipe and MLP

A deep learning project for human action recognition using **MediaPipe Pose** and **Multi-Layer Perceptron (MLP)**.

This project extracts 3D human pose landmarks from video sequences and classifies human actions into three categories: Jumping, Lunge, and Walking.

---

## 1. Project Overview

The objective of this project is to recognize human actions from video input by analyzing body movement patterns.

MediaPipe Pose is used to extract 3D body landmarks, which are then transformed into fixed-length sequences and used as input for an MLP-based classification model.

### Action Classes

| Class | Description |
|---|---|
| Jumping | Standing Broad Jump (제자리 멀리 뛰기) |
| Lunge | Lunge movement |
| Walking | Walking movement |

## 2. Technologies

| Category | Technologies |
|---|---|
| Programming Language | Python 3.10 |
| Pose Estimation | MediaPipe Pose |
| Deep Learning | PyTorch |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, OpenCV |
| Environment | Anaconda, VS Code |

## 3. Project Pipeline

The project consists of the following stages:

1. **Data Acquisition**  
   Collecting video data for each action class.

2. **Pose Extraction**  
   Extracting 3D body landmarks using MediaPipe Pose.

3. **Data Preprocessing**  
   Converting landmark data into 30-frame sequences and splitting the dataset into training and validation sets.

4. **Model Training**  
   Training an MLP classifier using PyTorch.

5. **Model Evaluation**  
   Evaluating model performance using accuracy, prediction results, and confusion matrices.

6. **Demo Implementation**  
   Visualizing predicted action labels and confidence scores on input videos.

## 4. Model Architecture

The model uses 3D pose landmark sequences as input.

| Parameter | Description |
|---|---|
| Input sequence length | 30 frames |
| Body landmarks | 33 landmarks |
| Features per frame | 99 (x, y, z) |
| Input dimensions | 30 × 99 |
| Model | Multi-Layer Perceptron (MLP) |
| Output classes | 3 |

The MLP classifier processes flattened pose sequences through fully connected layers and predicts one of the three action classes.

### Final Model

The final model was developed through iterative experiments with different data configurations.

- Dataset configuration: V3
- Model checkpoint: `checkpoints/best_mlp_v3.pth`
- Training script: `scripts/p3_train_mlp_v3.py`

## 5. Experiments

Several experiments were conducted to investigate the effects of different data configurations on action recognition performance.

| Experiment | Description |
|---|---|
| Baseline | Initial MLP model using 3D pose landmarks |
| World-only | Experiment using world landmark features |
| World + Image | Experiment combining world and image landmark features |
| V3 | Updated Jumping dataset using Standing Broad Jump videos |

The experiments were evaluated using validation results, confusion matrices, and prediction analysis.

Additional test evaluation was conducted using separately recorded videos.

## 6. Repository Structure

```text
AIML_Final_Project/
├── checkpoints/
│   ├── best_mlp.pth
│   ├── best_mlp_v2.pth
│   ├── best_mlp_v3.pth
│   ├── best_mlp_world_image.pth
│   └── best_mlp_world_only.pth
│
├── data/
│   ├── dataset/
│   ├── dataset_v2/
│   ├── dataset_v3/
│   ├── dataset_world_image/
│   ├── raw_keypoints/
│   ├── raw_keypoints_backup/
│   ├── raw_keypoints_broadjump/
│   ├── raw_keypoints_v2/
│   ├── test_keypoints/
│   ├── raw_videos/
│   ├── raw_videos_broadjump/
│   ├── test_videos/
│   ├── processed_clips/
│   └── processed_clips_broadjump/
│
├── results/
│   ├── demo_v3/
│   ├── test_v3/
│   ├── v3/
│   ├── world_image/
│   ├── world_only/
│   ├── confusion_matrix_val.csv
│   ├── confusion_matrix_val.png
│   └── validation_predictions.csv
│
├── scripts/
│   ├── p1_2_post_processing.py
│   ├── p1_3_compare.py
│   ├── p1_create_broadjump_keypoints.py
│   ├── p1_create_raw_keypoints.py
│   ├── p2_create_dataset.py
│   ├── p2_create_dataset_v3.py
│   ├── p3_train_mlp.py
│   ├── p3_train_mlp_v3.py
│   ├── p4_evaluate.py
│   ├── p4_evaluate_test.py
│   ├── p4_evaluate_v3.py
│   ├── p4_extract_test_keypoints.py
│   ├── p4_predict.py
│   └── p5_demo.py
│
├── utils/
├── .gitattributes
├── .gitignore
└── environment.yml
```

*Note: Some raw videos and generated demo files are excluded from version control through `.gitignore`.*

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/yanx2i/AIML_Final_Project.git
cd AIML_Final_Project
```

Create the Conda environment:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate ai_ml_final
```

## 8. Running the Demo

Run the demo script:

```bash
python scripts/p5_demo.py
```

The demo processes the test videos and displays the predicted action label and confidence score.

The generated demo videos are saved in:

```text
results/demo_v3/
```

## 9. Evaluation

Model performance is analyzed using the following metrics and visualizations:

- Validation Accuracy
- Test Accuracy
- Confusion Matrix
- Prediction Confidence
- Misclassified Sequence Analysis

The evaluation results are available in the `results/` directory.

## 10. Data Sources

Training videos were collected from publicly available online videos.

Test videos were recorded separately from the training data to evaluate the model on unseen inputs.

Original video sources should be referenced alongside the dataset documentation.

## 11. Limitations

- The model recognizes only three predefined action classes.
- Prediction performance may vary depending on camera angle, body visibility, and movement conditions.
- Overlapping sequence windows from the same video are not independent test samples.
- Misclassification can occur when a video contains multiple actions or ambiguous movements.

---

**Course Project | Human Action Recognition**  
Chung-Ang University | 2026
