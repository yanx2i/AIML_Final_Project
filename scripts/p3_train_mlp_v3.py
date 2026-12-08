
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


ROOT = Path(__file__).resolve().parent.parent

# v3: Standing Broad Jump + Lunge + Walking
DATA_DIR = ROOT / "data" / "dataset_v3"

MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save v3 model separately
CHECKPOINT_PATH = MODEL_DIR / "best_mlp_v3.pth"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

SEQ_LENGTH = 30
FEATURES_PER_FRAME = 99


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


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load v3 World-only dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    print("\nDataset shapes:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    # Validate input dimensions
    if X_train.ndim != 3 or X_train.shape[1:] != (
        SEQ_LENGTH, FEATURES_PER_FRAME
    ):
        raise ValueError(
            f"Expected X_train shape (N, 30, 99), got {X_train.shape}"
        )

    if X_val.ndim != 3 or X_val.shape[1:] != (
        SEQ_LENGTH, FEATURES_PER_FRAME
    ):
        raise ValueError(
            f"Expected X_val shape (N, 30, 99), got {X_val.shape}"
        )

    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Data and label counts do not match.")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = ActionMLP(
        input_size=SEQ_LENGTH * FEATURES_PER_FRAME,
        num_classes=3
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print(f"Model saved to: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
