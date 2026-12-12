
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from model import FashionCNN
from data_preprocessing import prepare_data


# Osnovna podešavanja
RANDOM_STATE = 42
EPOCHS = 10
LEARNING_RATE = 0.001

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = RESULTS_DIR / "best_model.pth"


def set_seed(seed=RANDOM_STATE):
    """Postavlja slučajna semena radi ponovljivosti eksperimenata."""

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
    """Proverava uspešnost modela na validacionom skupu."""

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


def train_model():
    """Pokreće kompletan proces treniranja i validacije modela."""

    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Uređaj za treniranje: {device}")

    train_loader, val_loader, test_loader = prepare_data()

    model = FashionCNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_accuracy = evaluate(
            model, val_loader, criterion, device
        )

        print(f"\nEpoha {epoch + 1}/{EPOCHS}")
        print(f"Trening loss: {train_loss:.4f}")
        print(f"Trening accuracy: {train_accuracy * 100:.2f}%")
        print(f"Validacioni loss: {val_loss:.4f}")
        print(f"Validacioni accuracy: {val_accuracy * 100:.2f}%")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            torch.save(model.state_dict(), MODEL_PATH)

            print("Sačuvan je novi najbolji model.")

    print("\nTreniranje je završeno!")
    print(f"Najbolja validaciona tačnost: {best_val_accuracy * 100:.2f}%")
    print(f"Model je sačuvan na lokaciji: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
