
import csv
import time
import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, ParameterSampler

from cross_validation import (
    set_seed,
    train_configuration,
    RANDOM_STATE,
    N_SPLITS,
    load_data
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS_DIR / "hyperparameter_search_results.csv"
PLOT_PATH = RESULTS_DIR / "hyperparameter_search_comparison.png"

# Prostor za automatsku pretragu hiperparametara.
PARAMETER_SPACE = {
    "fc_units": [128, 256],
    "dropout": [0.25, 0.5],
    "learning_rate": [0.0005, 0.001]
}

N_ITER = 3


def save_search_results(results):
    """Čuva rezultate automatske pretrage u CSV fajl."""

    sorted_results = sorted(
        results,
        key=lambda result: result["mean_accuracy"],
        reverse=True
    )

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(sorted_results[0].keys())
        )
        writer.writeheader()
        writer.writerows(sorted_results)

    print(f"\nRezultati su sačuvani u: {CSV_PATH}")


def create_search_plot(results):
    """Prikazuje poređenje testiranih kombinacija."""

    sorted_results = sorted(
        results,
        key=lambda result: result["mean_accuracy"],
        reverse=True
    )

    names = [
        result["configuration"]
        for result in sorted_results
    ]

    accuracies = [
        result["mean_accuracy"] * 100
        for result in sorted_results
    ]

    plt.figure(figsize=(9, 5))
    plt.bar(names, accuracies)

    plt.title("Random Search - poređenje hiperparametara")
    plt.xlabel("Konfiguracija")
    plt.ylabel("Prosečna validaciona tačnost (%)")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()

    print(f"Grafikon je sačuvan u: {PLOT_PATH}")


def run_hyperparameter_search():
    """Automatski pretražuje kombinacije hiperparametara."""

    set_seed(RANDOM_STATE)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("AUTOMATSKA OPTIMIZACIJA HIPERPARAMETARA")
    print("----------------------------------------")
    print(f"Uređaj: {device}")
    print(f"Broj kombinacija: {N_ITER}")
    print(f"Broj foldova: {N_SPLITS}")

    X_train, y_train, _, _ = load_data()

    cross_validator = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    folds = list(
        cross_validator.split(X_train, y_train)
    )

    sampled_parameters = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=N_ITER,
            random_state=RANDOM_STATE
        )
    )

    results = []
    search_start_time = time.time()

    for index, parameters in enumerate(
        sampled_parameters,
        start=1
    ):

        configuration = {
            "name": f"CNN_HPO_{index}",
            "conv_channels": (32, 64),
            "fc_units": parameters["fc_units"],
            "dropout": parameters["dropout"],
            "learning_rate": parameters["learning_rate"]
        }

        print("\nIzabrani hiperparametri:")
        print(parameters)

        result = train_configuration(
            configuration,
            folds,
            X_train,
            y_train,
            device
        )

        results.append(result)

        save_search_results(results)

    create_search_plot(results)

    total_time = time.time() - search_start_time

    best_result = max(
        results,
        key=lambda result: result["mean_accuracy"]
    )

    print("\n" + "=" * 55)
    print("REZULTATI AUTOMATSKE OPTIMIZACIJE")
    print("=" * 55)

    for result in sorted(
        results,
        key=lambda item: item["mean_accuracy"],
        reverse=True
    ):
        print(
            f"{result['configuration']}: "
            f"{result['mean_accuracy'] * 100:.2f}%"
        )

    print("\nNajbolja pronađena kombinacija:")
    print(best_result)

    print(
        f"\nUkupno vreme pretrage: "
        f"{total_time / 60:.2f} minuta"
    )

    print("\nAutomatska optimizacija je završena!")


if __name__ == "__main__":
    run_hyperparameter_search()
