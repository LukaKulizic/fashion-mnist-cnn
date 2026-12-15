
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
    """Učitava ceo trening i test skup iz CSV fajlova."""

    train_data = pd.read_csv(TRAIN_PATH)
    test_data = pd.read_csv(TEST_PATH)

    X_train = train_data.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y_train = train_data["label"].to_numpy(dtype=np.int64)

    X_test = test_data.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y_test = test_data["label"].to_numpy(dtype=np.int64)

    return X_train, y_train, X_test, y_test


def prepare_images(X):
    """Normalizuje slike i menja njihove dimenzije za CNN."""

    X = X / 255.0
    X = X.reshape(-1, 1, 28, 28)

    return torch.tensor(X, dtype=torch.float32)


def create_data_loader(X, y, shuffle=False):
    """Kreira DataLoader za prosleđeni skup podataka."""

    images_tensor = prepare_images(X)
    labels_tensor = torch.tensor(y, dtype=torch.long)

    dataset = TensorDataset(images_tensor, labels_tensor)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None
    )


def prepare_fold_data(X_train, y_train, X_val, y_val):
    """Priprema trening i validacione podatke za jedan fold."""

    train_loader = create_data_loader(
        X_train,
        y_train,
        shuffle=True
    )

    val_loader = create_data_loader(
        X_val,
        y_val,
        shuffle=False
    )

    return train_loader, val_loader


def prepare_full_train_loader(X_train, y_train):
    """Priprema kompletan trening skup za završno treniranje modela."""

    return create_data_loader(
        X_train,
        y_train,
        shuffle=True
    )


def prepare_test_loader(X_test, y_test):
    """Priprema odvojenog test skupa."""

    return create_data_loader(
        X_test,
        y_test,
        shuffle=False
    )


def prepare_data():
    """
    Priprema početnu stratifikovanu podelu 80:20.
    Zadržana je zbog kompatibilnosti sa početnim trening skriptom.
    """

    X_train, y_train, X_test, y_test = load_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    train_loader, val_loader = prepare_fold_data(
        X_train,
        y_train,
        X_val,
        y_val
    )

    test_loader = prepare_test_loader(X_test, y_test)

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
