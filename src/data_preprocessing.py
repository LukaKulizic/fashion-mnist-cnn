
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


def validate_data(data, dataset_name):
    """Proverava ispravnost učitanog Fashion MNIST skupa."""

    if data.empty:
        raise ValueError(f"{dataset_name}: skup podataka je prazan.")

    if "label" not in data.columns:
        raise ValueError(f"{dataset_name}: nedostaje kolona 'label'.")

    pixel_columns = [column for column in data.columns if column != "label"]

    if len(pixel_columns) != 784:
        raise ValueError(
            f"{dataset_name}: očekivano je 784 piksela, "
            f"a pronađeno je {len(pixel_columns)}."
        )

    if data.isnull().values.any():
        raise ValueError(f"{dataset_name}: pronađene su nedostajuće vrednosti.")

    try:
        pixels = data[pixel_columns].to_numpy(dtype=np.float64)
        labels = data["label"].to_numpy(dtype=np.float64)
    except (ValueError, TypeError):
        raise ValueError(
            f"{dataset_name}: podaci moraju sadržati numeričke vrednosti."
        )

    if not np.isfinite(pixels).all() or not np.isfinite(labels).all():
        raise ValueError(f"{dataset_name}: pronađene su neispravne numeričke vrednosti.")

    if pixels.min() < 0 or pixels.max() > 255:
        raise ValueError(
            f"{dataset_name}: vrednosti piksela moraju biti u opsegu 0–255."
        )

    if not np.equal(pixels, np.floor(pixels)).all():
        raise ValueError(f"{dataset_name}: vrednosti piksela moraju biti celobrojne.")

    if not np.equal(labels, np.floor(labels)).all():
        raise ValueError(f"{dataset_name}: oznake klasa moraju biti celobrojne.")

    if not np.isin(labels, np.arange(10)).all():
        raise ValueError(f"{dataset_name}: oznake klasa moraju biti u opsegu 0–9.")


def load_data():
    """Učitava i proverava ceo trening i test skup iz CSV fajlova."""

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Nije pronađen trening skup: {TRAIN_PATH}")

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Nije pronađen test skup: {TEST_PATH}")

    train_data = pd.read_csv(TRAIN_PATH)
    test_data = pd.read_csv(TEST_PATH)

    validate_data(train_data, "Trening skup")
    validate_data(test_data, "Test skup")

    train_pixel_columns = [c for c in train_data.columns if c != "label"]
    test_pixel_columns = [c for c in test_data.columns if c != "label"]

    if train_pixel_columns != test_pixel_columns:
        raise ValueError("Trening i test skup nemaju iste kolone piksela.")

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
