
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


# Putanje do projekta i podataka
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

TRAIN_PATH = DATA_DIR / "fashion-mnist_train.csv"
TEST_PATH = DATA_DIR / "fashion-mnist_test.csv"


# Parametri pripreme podataka
RANDOM_STATE = 42
BATCH_SIZE = 64
VALIDATION_SIZE = 0.2


def load_data():
    """Učitava trening i test podatke iz CSV fajlova."""

    train_data = pd.read_csv(TRAIN_PATH)
    test_data = pd.read_csv(TEST_PATH)

    X_train = train_data.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y_train = train_data["label"].to_numpy(dtype=np.int64)

    X_test = test_data.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y_test = test_data["label"].to_numpy(dtype=np.int64)

    return X_train, y_train, X_test, y_test


def prepare_data():
    """Normalizuje podatke, deli trening skup i priprema PyTorch DataLoader objekte."""

    X_train, y_train, X_test, y_test = load_data()

    # Normalizacija vrednosti piksela sa 0-255 na 0-1
    X_train = X_train / 255.0
    X_test = X_test / 255.0

    # Podela trening skupa na trening i validacioni skup
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    # Promena dimenzija: 784 -> 1 x 28 x 28
    X_train = X_train.reshape(-1, 1, 28, 28)
    X_val = X_val.reshape(-1, 1, 28, 28)
    X_test = X_test.reshape(-1, 1, 28, 28)

    # Pretvaranje podataka u PyTorch tenzore
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Kreiranje skupova podataka
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    # Kreiranje DataLoader objekata
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = prepare_data()

    print("Priprema podataka je uspešno završena!")
    print(f"Broj trening primera: {len(train_loader.dataset)}")
    print(f"Broj validacionih primera: {len(val_loader.dataset)}")
    print(f"Broj test primera: {len(test_loader.dataset)}")

    images, labels = next(iter(train_loader))

    print(f"\nDimenzije jednog batch-a slika: {images.shape}")
    print(f"Dimenzije jednog batch-a oznaka: {labels.shape}")
    print(f"Minimalna vrednost piksela: {images.min().item():.4f}")
    print(f"Maksimalna vrednost piksela: {images.max().item():.4f}")
