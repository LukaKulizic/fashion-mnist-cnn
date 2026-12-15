
import random
import time
import csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import mlflow

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from model import FashionCNN
from data_preprocessing import (
    load_data,
    prepare_full_train_loader,
    prepare_test_loader
)


# Osnovni parametri
RANDOM_STATE = 42
EPOCHS = 10
LEARNING_RATE = 0.001
OPTIMIZER_NAME = "Adam"

# Izabrana konfiguracija na osnovu Cross-Validation rezultata
CONV_CHANNELS = (32, 64)
FC_UNITS = 256
DROPOUT = 0.25

# Nazivi klasa Fashion MNIST skupa
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


# Putanje do projekta i rezultata
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = RESULTS_DIR / "final_model.pth"
HISTORY_PATH = RESULTS_DIR / "final_training_history.csv"
METRICS_PATH = RESULTS_DIR / "final_metrics.csv"
REPORT_PATH = RESULTS_DIR / "classification_report.csv"
CURVES_PATH = RESULTS_DIR / "final_learning_curves.png"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"


# MLflow podešavanja
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Fashion-MNIST-CNN")


def set_seed(seed=RANDOM_STATE):
    """Postavlja seed radi ponovljivosti eksperimenta."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Trenira model tokom jedne epohe."""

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


def evaluate_model(model, test_loader, criterion, device):
    """Evaluira model na odvojenom test skupu."""

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    start_time = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()

    test_time = time.time() - start_time

    average_loss = total_loss / len(test_loader.dataset)
    accuracy = accuracy_score(all_labels, all_predictions)

    return (
        average_loss,
        accuracy,
        np.array(all_labels),
        np.array(all_predictions),
        test_time
    )


def save_training_history(history):
    """Čuva metrike treninga u CSV fajl."""

    dataframe = pd.DataFrame(history)
    dataframe.to_csv(HISTORY_PATH, index=False)


def save_final_metrics(metrics):
    """Čuva završne metrike modela u CSV fajl."""

    dataframe = pd.DataFrame([metrics])
    dataframe.to_csv(METRICS_PATH, index=False)


def create_learning_curves(history):
    """Kreira grafikone gubitka i tačnosti tokom treninga."""

    epochs = range(1, EPOCHS + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, history["train_loss"], marker="o")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoha")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs,
        [accuracy * 100 for accuracy in history["train_accuracy"]],
        marker="o"
    )
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoha")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(CURVES_PATH, dpi=150)
    plt.close(figure)


def create_confusion_matrix(y_true, y_pred):
    """Kreira i čuva matricu konfuzije."""

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(10))
    )

    figure, axis = plt.subplots(figsize=(10, 8))

    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predviđena klasa",
        ylabel="Stvarna klasa",
        title="Confusion Matrix - Fashion MNIST"
    )

    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                format(matrix[row, column], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black"
            )

    figure.tight_layout()
    figure.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(figure)


def run_final_evaluation():
    """Trenira konačni model i izvršava završnu evaluaciju."""

    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Uređaj za treniranje: {device}")
    print("Izabrana konfiguracija: CNN_Large_FC")

    # Učitavanje kompletnog trening i odvojenog test skupa
    X_train, y_train, X_test, y_test = load_data()

    train_loader = prepare_full_train_loader(X_train, y_train)
    test_loader = prepare_test_loader(X_test, y_test)

    print(f"Broj trening primera: {len(train_loader.dataset)}")
    print(f"Broj test primera: {len(test_loader.dataset)}")

    # Kreiranje modela
    model = FashionCNN(
        conv_channels=CONV_CHANNELS,
        fc_units=FC_UNITS,
        dropout=DROPOUT
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": []
    }

    with mlflow.start_run(run_name="CNN_Large_FC_Final"):

        mlflow.log_params({
            "configuration": "CNN_Large_FC",
            "conv_channels": str(CONV_CHANNELS),
            "fc_units": FC_UNITS,
            "dropout": DROPOUT,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "optimizer": OPTIMIZER_NAME,
            "batch_size": 64,
            "random_state": RANDOM_STATE,
            "loss_function": "CrossEntropyLoss",
            "device": str(device),
            "training_samples": len(train_loader.dataset),
            "test_samples": len(test_loader.dataset)
        })

        print("\n" + "=" * 55)
        print("ZAVRŠNO TRENIRANJE MODELA")
        print("=" * 55)

        training_start_time = time.time()

        for epoch in range(EPOCHS):

            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )

            history["epoch"].append(epoch + 1)
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_accuracy
            }, step=epoch + 1)

            print(f"\nEpoha {epoch + 1}/{EPOCHS}")
            print(f"Training loss: {train_loss:.4f}")
            print(f"Training accuracy: {train_accuracy * 100:.2f}%")

        training_time = time.time() - training_start_time

        # Čuvanje konačnog modela nakon 10 epoha
        torch.save(model.state_dict(), MODEL_PATH)

        # Čuvanje istorije treninga i grafikona
        save_training_history(history)
        create_learning_curves(history)

        print("\nZavršno treniranje je završeno.")
        print(f"Vreme treniranja: {training_time / 60:.2f} minuta")

        # Završna evaluacija na test skupu
        print("\n" + "=" * 55)
        print("ZAVRŠNA EVALUACIJA NA TEST SKUPU")
        print("=" * 55)

        test_loss, test_accuracy, y_true, y_pred, test_time = (
            evaluate_model(
                model,
                test_loader,
                criterion,
                device
            )
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(10)),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )

        print(f"\nTest loss: {test_loss:.4f}")
        print(f"Test accuracy: {test_accuracy * 100:.2f}%")
        print(f"Precision (macro): {report['macro avg']['precision']:.4f}")
        print(f"Recall (macro): {report['macro avg']['recall']:.4f}")
        print(f"F1-score (macro): {report['macro avg']['f1-score']:.4f}")
        print(f"Vreme testiranja: {test_time:.2f} sekundi")

        print("\nIzveštaj klasifikacije:")
        print(
            classification_report(
                y_true,
                y_pred,
                labels=list(range(10)),
                target_names=CLASS_NAMES,
                zero_division=0
            )
        )

        # Čuvanje izveštaja i matrice konfuzije
        pd.DataFrame(report).transpose().to_csv(
            REPORT_PATH,
            index=True,
            index_label="class"
        )

        create_confusion_matrix(y_true, y_pred)

        model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

        final_metrics = {
            "configuration": "CNN_Large_FC",
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "precision_macro": report["macro avg"]["precision"],
            "recall_macro": report["macro avg"]["recall"],
            "f1_macro": report["macro avg"]["f1-score"],
            "training_time_seconds": training_time,
            "test_time_seconds": test_time,
            "total_parameters": total_parameters,
            "model_size_mb": model_size_mb
        }

        save_final_metrics(final_metrics)

        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_precision_macro": report["macro avg"]["precision"],
            "test_recall_macro": report["macro avg"]["recall"],
            "test_f1_macro": report["macro avg"]["f1-score"],
            "training_time_seconds": training_time,
            "test_time_seconds": test_time,
            "total_parameters": total_parameters,
            "model_size_mb": model_size_mb
        })

        # Čuvanje artefakata u MLflow
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(HISTORY_PATH))
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(REPORT_PATH))
        mlflow.log_artifact(str(CURVES_PATH))
        mlflow.log_artifact(str(CONFUSION_MATRIX_PATH))

    print("\n" + "=" * 55)
    print("ZAVRŠNI REZULTATI")
    print("=" * 55)
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Broj parametara: {total_parameters:,}")
    print(f"Veličina modela: {model_size_mb:.2f} MB")
    print("\nSvi rezultati su uspešno sačuvani!")


if __name__ == "__main__":
    run_final_evaluation()
