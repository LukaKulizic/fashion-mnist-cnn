
import random
import time
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import mlflow

from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from model import FashionCNN
from data_preprocessing import load_data, prepare_fold_data


# Osnovni parametri eksperimenta
RANDOM_STATE = 42
N_SPLITS = 3
EPOCHS = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 64
OPTIMIZER_NAME = "Adam"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS_DIR / "cv_results.csv"
PLOT_PATH = RESULTS_DIR / "cv_comparison.png"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Fashion-MNIST-CNN")


# Pet CNN konfiguracija
CONFIGURATIONS = [
    {
        "name": "CNN_Baseline",
        "conv_channels": (32, 64),
        "fc_units": 128,
        "dropout": 0.25,
        "learning_rate": 0.001
    },
    {
        "name": "CNN_Small",
        "conv_channels": (16, 32),
        "fc_units": 64,
        "dropout": 0.25,
        "learning_rate": 0.001
    },
    {
        "name": "CNN_Large_FC",
        "conv_channels": (32, 64),
        "fc_units": 256,
        "dropout": 0.25,
        "learning_rate": 0.001
    },
    {
        "name": "CNN_Deep",
        "conv_channels": (32, 64, 128),
        "fc_units": 128,
        "dropout": 0.30,
        "learning_rate": 0.001
    },
    {
        "name": "CNN_High_Dropout",
        "conv_channels": (32, 64),
        "fc_units": 128,
        "dropout": 0.50,
        "learning_rate": 0.0005
    }
]


def set_seed(seed=RANDOM_STATE):
    """Postavlja seed radi ponovljivosti eksperimenata."""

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


def train_configuration(configuration, folds, X_train, y_train, device):
    """Trenira jednu konfiguraciju kroz sve foldove."""

    configuration_name = configuration["name"]

    print("\n" + "#" * 60)
    print(f"KONFIGURACIJA: {configuration_name}")
    print("#" * 60)

    fold_accuracies = []
    fold_losses = []
    fold_times = []

    with mlflow.start_run(run_name=f"{configuration_name}_CV"):

        mlflow.log_params({
            "configuration": configuration_name,
            "conv_channels": str(configuration["conv_channels"]),
            "fc_units": configuration["fc_units"],
            "dropout": configuration["dropout"],
            "epochs": EPOCHS,
            "learning_rate": configuration["learning_rate"],
            "optimizer": OPTIMIZER_NAME,
            "batch_size": BATCH_SIZE,
            "random_state": RANDOM_STATE,
            "n_splits": N_SPLITS,
            "loss_function": "CrossEntropyLoss",
            "device": str(device)
        })

        for fold_number, (train_indices, val_indices) in enumerate(
            folds, start=1
        ):

            print("\n" + "=" * 50)
            print(f"{configuration_name} - FOLD {fold_number}/{N_SPLITS}")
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

            # Svaki fold počinje od nove inicijalizacije modela.
            set_seed(RANDOM_STATE)

            model = FashionCNN(
                conv_channels=configuration["conv_channels"],
                fc_units=configuration["fc_units"],
                dropout=configuration["dropout"]
            ).to(device)

            criterion = nn.CrossEntropyLoss()

            optimizer = optim.Adam(
                model.parameters(),
                lr=configuration["learning_rate"]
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
            fold_times.append(fold_time)

            mlflow.log_metrics({
                f"fold_{fold_number}_best_val_accuracy": best_val_accuracy,
                f"fold_{fold_number}_best_val_loss": best_val_loss,
                f"fold_{fold_number}_training_time_seconds": fold_time
            })

            print(f"\nNajbolja tačnost folda: {best_val_accuracy * 100:.2f}%")
            print(f"Najbolji validacioni loss: {best_val_loss:.4f}")
            print(f"Vreme treniranja: {fold_time:.2f} sekundi")

        mean_accuracy = float(np.mean(fold_accuracies))
        std_accuracy = float(np.std(fold_accuracies))
        mean_loss = float(np.mean(fold_losses))
        total_time = float(sum(fold_times))

        mlflow.log_metrics({
            "mean_val_accuracy": mean_accuracy,
            "std_val_accuracy": std_accuracy,
            "mean_val_loss": mean_loss,
            "total_training_time_seconds": total_time
        })

    result = {
        "configuration": configuration_name,
        "conv_channels": str(configuration["conv_channels"]),
        "fc_units": configuration["fc_units"],
        "dropout": configuration["dropout"],
        "learning_rate": configuration["learning_rate"],
        "fold_1_accuracy": fold_accuracies[0],
        "fold_2_accuracy": fold_accuracies[1],
        "fold_3_accuracy": fold_accuracies[2],
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy,
        "mean_val_loss": mean_loss,
        "training_time_seconds": total_time
    }

    print("\nRezultat konfiguracije:", configuration_name)
    print(f"Prosečna tačnost: {mean_accuracy * 100:.2f}%")
    print(f"Standardna devijacija: {std_accuracy * 100:.2f}%")
    print(f"Prosečan validation loss: {mean_loss:.4f}")
    print(f"Ukupno vreme: {total_time / 60:.2f} minuta")

    return result


def save_results(results):
    """Čuva rezultate svih konfiguracija u CSV fajl."""

    if not results:
        raise ValueError("Nema rezultata za čuvanje.")

    fieldnames = list(results[0].keys())

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(results)

    print(f"\nRezultati su sačuvani u: {CSV_PATH}")


def create_comparison_plot(results):
    """Kreira grafikon poređenja prosečne tačnosti konfiguracija."""

    names = [result["configuration"] for result in results]

    accuracies = [
        result["mean_accuracy"] * 100
        for result in results
    ]

    deviations = [
        result["std_accuracy"] * 100
        for result in results
    ]

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.bar(
        names,
        accuracies,
        yerr=deviations,
        capsize=5
    )

    axis.set_title("Poređenje CNN konfiguracija")
    axis.set_xlabel("CNN konfiguracija")
    axis.set_ylabel("Prosečna validaciona tačnost (%)")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.3)

    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    plt.close(figure)

    print(f"Grafikon je sačuvan u: {PLOT_PATH}")


def run_cross_validation():
    """Pokreće 3-fold Cross-Validation za svih pet konfiguracija."""

    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Uređaj za treniranje: {device}")
    print(f"Broj konfiguracija: {len(CONFIGURATIONS)}")
    print(f"Broj foldova: {N_SPLITS}")
    print(f"Broj epoha po foldu: {EPOCHS}")

    X_train, y_train, _, _ = load_data()

    # Isti foldovi koriste se za svih pet konfiguracija.
    cross_validator = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    folds = list(cross_validator.split(X_train, y_train))

    print("\nProvera podele:")
    for fold_number, (train_indices, val_indices) in enumerate(
        folds, start=1
    ):
        print(
            f"Fold {fold_number}: "
            f"{len(train_indices)} trening, "
            f"{len(val_indices)} validacionih primera"
        )

    all_results = []
    experiment_start_time = time.time()

    for configuration in CONFIGURATIONS:

        result = train_configuration(
            configuration,
            folds,
            X_train,
            y_train,
            device
        )

        all_results.append(result)

        # Čuvanje rezultata nakon svake konfiguracije.
        save_results(all_results)

    create_comparison_plot(all_results)

    total_experiment_time = time.time() - experiment_start_time

    # Sortiranje od najbolje ka najslabijoj konfiguraciji.
    sorted_results = sorted(
        all_results,
        key=lambda result: result["mean_accuracy"],
        reverse=True
    )

    print("\n" + "=" * 65)
    print("KONAČNO POREĐENJE CNN KONFIGURACIJA")
    print("=" * 65)

    for position, result in enumerate(sorted_results, start=1):
        print(
            f"{position}. {result['configuration']}: "
            f"{result['mean_accuracy'] * 100:.2f}% "
            f"(± {result['std_accuracy'] * 100:.2f}%)"
        )

    best_configuration = sorted_results[0]

    print("\nNajuspešnija konfiguracija:")
    print(best_configuration["configuration"])
    print(
        f"Prosečna validaciona tačnost: "
        f"{best_configuration['mean_accuracy'] * 100:.2f}%"
    )

    print(
        f"\nUkupno vreme eksperimenta: "
        f"{total_experiment_time / 60:.2f} minuta"
    )

    print("\nSvi eksperimenti su uspešno završeni!")


if __name__ == "__main__":
    run_cross_validation()
