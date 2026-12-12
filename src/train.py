
import random
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import mlflow

from pathlib import Path
from model import FashionCNN
from data_preprocessing import prepare_data

RANDOM_STATE = 42
EPOCHS = 10
LEARNING_RATE = 0.001
OPTIMIZER_NAME = "Adam"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = RESULTS_DIR / "best_model.pth"
HISTORY_PATH = RESULTS_DIR / "training_history.csv"
PLOT_PATH = RESULTS_DIR / "learning_curves.png"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Fashion-MNIST-CNN")


def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct_predictions += (predictions == labels).sum().item()
        total_predictions += labels.size(0)

    average_loss = total_loss / total_predictions
    accuracy = correct_predictions / total_predictions

    return average_loss, accuracy


def evaluate(model, data_loader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.size(0)

    average_loss = total_loss / total_predictions
    accuracy = correct_predictions / total_predictions

    return average_loss, accuracy


def save_history(history):
    with open(HISTORY_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ])

        for i in range(len(history["train_loss"])):
            writer.writerow([
                i + 1,
                history["train_loss"][i],
                history["train_accuracy"][i],
                history["val_loss"][i],
                history["val_accuracy"][i]
            ])


def create_learning_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, history["train_loss"], label="Trening")
    axes[0].plot(epochs, history["val_loss"], label="Validacija")
    axes[0].set_title("Loss tokom treniranja")
    axes[0].set_xlabel("Epoha")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["train_accuracy"], label="Trening")
    axes[1].plot(epochs, history["val_accuracy"], label="Validacija")
    axes[1].set_title("Accuracy tokom treniranja")
    axes[1].set_xlabel("Epoha")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    plt.show()
    plt.close(figure)


def train_model():
    set_seed()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Uređaj za treniranje: {device}")

    train_loader, val_loader, test_loader = prepare_data()

    model = FashionCNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_val_accuracy = 0.0

    with mlflow.start_run(run_name="CNN_Baseline"):

        # Beleženje parametara eksperimenta
        mlflow.log_params({
            "architecture": "FashionCNN",
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "optimizer": OPTIMIZER_NAME,
            "batch_size": 64,
            "random_state": RANDOM_STATE,
            "device": str(device),
            "loss_function": "CrossEntropyLoss"
        })

        for epoch in range(EPOCHS):
            train_loss, train_accuracy = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )

            val_loss, val_accuracy = evaluate(
                model, val_loader, criterion, device
            )

            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)

            print(f"\nEpoha {epoch + 1}/{EPOCHS}")
            print(f"Trening loss: {train_loss:.4f}")
            print(f"Trening accuracy: {train_accuracy * 100:.2f}%")
            print(f"Validacioni loss: {val_loss:.4f}")
            print(f"Validacioni accuracy: {val_accuracy * 100:.2f}%")

            # Beleženje metrika za svaku epohu
            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, step=epoch + 1)

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(model.state_dict(), MODEL_PATH)
                print("Sačuvan je novi najbolji model.")

        # Čuvanje istorije i grafikona
        save_history(history)
        create_learning_curves(history)

        # Beleženje najboljih rezultata
        mlflow.log_metrics({
            "best_val_accuracy": best_val_accuracy,
            "best_val_loss": min(history["val_loss"])
        })

        # Čuvanje fajlova u MLflow eksperimentu
        mlflow.log_artifact(str(HISTORY_PATH))
        mlflow.log_artifact(str(PLOT_PATH))
        mlflow.log_artifact(str(MODEL_PATH))

    print("\nTreniranje je završeno!")
    print(f"Najbolja validaciona tačnost: {best_val_accuracy * 100:.2f}%")
    print(f"Istorija treniranja: {HISTORY_PATH}")
    print(f"Grafikoni: {PLOT_PATH}")
    print(f"Najbolji model: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
