
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow

from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from model import FashionCNN
from data_preprocessing import load_data, prepare_fold_data


RANDOM_STATE = 42
N_SPLITS = 3
EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 64
OPTIMIZER_NAME = "Adam"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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


def evaluate(model, data_loader, criterion, device):
    """Evaluira model na validacionom skupu."""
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


def run_cross_validation():
    """Pokreće 3-fold Cross-Validation za baseline CNN konfiguraciju."""

    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Uređaj za treniranje: {device}")
    print(f"Broj foldova: {N_SPLITS}")
    print(f"Broj epoha: {EPOCHS}")

    X_train, y_train, X_test, y_test = load_data()

    cross_validator = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_accuracies = []
    fold_losses = []
    total_start_time = time.time()

    with mlflow.start_run(run_name="CNN_Baseline_CV"):

        mlflow.log_params({
            "architecture": "FashionCNN",
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "optimizer": OPTIMIZER_NAME,
            "batch_size": BATCH_SIZE,
            "random_state": RANDOM_STATE,
            "n_splits": N_SPLITS,
            "loss_function": "CrossEntropyLoss",
            "device": str(device)
        })

        for fold_number, (train_indices, val_indices) in enumerate(
            cross_validator.split(X_train, y_train),
            start=1
        ):

            print("\n" + "=" * 50)
            print(f"FOLD {fold_number}/{N_SPLITS}")
            print("=" * 50)

            fold_start_time = time.time()

            X_fold_train = X_train[train_indices]
            y_fold_train = y_train[train_indices]

            X_fold_val = X_train[val_indices]
            y_fold_val = y_train[val_indices]

            train_loader, val_loader = prepare_fold_data(
                X_fold_train,
                y_fold_train,
                X_fold_val,
                y_fold_val
            )

            # Svaki fold dobija novu inicijalizaciju modela.
            set_seed(RANDOM_STATE)

            model = FashionCNN().to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(
                model.parameters(),
                lr=LEARNING_RATE
            )

            best_val_accuracy = 0.0
            best_val_loss = float("inf")

            for epoch in range(EPOCHS):

                train_loss, train_accuracy = train_one_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    device
                )

                val_loss, val_accuracy = evaluate(
                    model,
                    val_loader,
                    criterion,
                    device
                )

                print(f"\nEpoha {epoch + 1}/{EPOCHS}")
                print(f"Trening loss: {train_loss:.4f}")
                print(f"Trening accuracy: {train_accuracy * 100:.2f}%")
                print(f"Validacioni loss: {val_loss:.4f}")
                print(f"Validacioni accuracy: {val_accuracy * 100:.2f}%")

                mlflow.log_metrics({
                    f"fold_{fold_number}_train_loss": train_loss,
                    f"fold_{fold_number}_train_accuracy": train_accuracy,
                    f"fold_{fold_number}_val_loss": val_loss,
                    f"fold_{fold_number}_val_accuracy": val_accuracy
                }, step=epoch + 1)

                if val_accuracy > best_val_accuracy:
                    best_val_accuracy = val_accuracy

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

            fold_time = time.time() - fold_start_time

            fold_accuracies.append(best_val_accuracy)
            fold_losses.append(best_val_loss)

            mlflow.log_metrics({
                f"fold_{fold_number}_best_val_accuracy": best_val_accuracy,
                f"fold_{fold_number}_best_val_loss": best_val_loss,
                f"fold_{fold_number}_training_time_seconds": fold_time
            })

            print(f"\nNajbolja tačnost folda: {best_val_accuracy * 100:.2f}%")
            print(f"Najbolji validacioni loss: {best_val_loss:.4f}")
            print(f"Vreme treniranja folda: {fold_time:.2f} sekundi")

        mean_accuracy = float(np.mean(fold_accuracies))
        std_accuracy = float(np.std(fold_accuracies))
        mean_loss = float(np.mean(fold_losses))

        total_time = time.time() - total_start_time

        mlflow.log_metrics({
            "mean_val_accuracy": mean_accuracy,
            "std_val_accuracy": std_accuracy,
            "mean_val_loss": mean_loss,
            "total_training_time_seconds": total_time
        })

    print("\n" + "=" * 50)
    print("ZAVRŠNI REZULTATI CROSS-VALIDATION")
    print("=" * 50)

    for i, accuracy in enumerate(fold_accuracies, start=1):
        print(f"Fold {i} accuracy: {accuracy * 100:.2f}%")

    print(f"\nProsečna validaciona tačnost: {mean_accuracy * 100:.2f}%")
    print(f"Standardna devijacija: {std_accuracy * 100:.2f}%")
    print(f"Prosečan validacioni loss: {mean_loss:.4f}")
    print(f"Ukupno vreme treniranja: {total_time / 60:.2f} minuta")

    print("\nCross-Validation je završen!")
    print("Rezultati su sačuvani u MLflow eksperimentu.")


if __name__ == "__main__":
    run_cross_validation()
