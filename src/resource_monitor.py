
import os
import time
import psutil
import torch
import pandas as pd

from model import FashionCNN
from data_preprocessing import load_data, prepare_test_loader


def main():
    # Praćenje memorije Python procesa
    process = psutil.Process(os.getpid())

    # Kreiranje najbolje CNN konfiguracije
    model = FashionCNN(
        conv_channels=(32, 64),
        fc_units=256,
        dropout=0.25
    )

    # Učitavanje prethodno istreniranog modela
    model.load_state_dict(
        torch.load(
            "results/final_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    # Učitavanje test skupa
    _, _, X_test, y_test = load_data()
    test_loader = prepare_test_loader(X_test, y_test)

    # Početna zauzetost memorije
    memory_before = process.memory_info().rss / (1024 ** 2)
    peak_memory = memory_before

    # Merenje vremena inferencije
    start_time = time.perf_counter()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            # Praćenje maksimalne zauzetosti RAM-a
            current_memory = process.memory_info().rss / (1024 ** 2)
            peak_memory = max(peak_memory, current_memory)

    inference_time = time.perf_counter() - start_time
    accuracy = 100 * correct / total

    # Čuvanje rezultata
    results = pd.DataFrame([{
        "memory_before_mb": round(memory_before, 2),
        "peak_memory_mb": round(peak_memory, 2),
        "inference_time_seconds": round(inference_time, 3),
        "test_accuracy_percent": round(accuracy, 2)
    }])

    results.to_csv(
        "results/resource_metrics.csv",
        index=False
    )

    # Ispis rezultata
    print("\nEvaluacija resursa je završena!")
    print("--------------------------------")
    print(f"Početna zauzetost RAM-a: {memory_before:.2f} MB")
    print(f"Maksimalna zauzetost RAM-a: {peak_memory:.2f} MB")
    print(f"Vreme inferencije: {inference_time:.3f} sekundi")
    print(f"Test accuracy: {accuracy:.2f}%")
    print("--------------------------------")
    print("Rezultati su sačuvani u results/resource_metrics.csv")


if __name__ == "__main__":
    main()
