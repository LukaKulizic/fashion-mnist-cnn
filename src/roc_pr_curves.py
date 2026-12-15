
import numpy as np
import torch
import matplotlib.pyplot as plt
import mlflow

from pathlib import Path
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from model import FashionCNN
from data_preprocessing import load_data, prepare_test_loader


# Putanje
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_PATH = RESULTS_DIR / "final_model.pth"
ROC_PATH = RESULTS_DIR / "roc_curves.png"
PR_PATH = RESULTS_DIR / "precision_recall_curves.png"

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Učitavanje podataka
    _, _, X_test, y_test = load_data()
    test_loader = prepare_test_loader(X_test, y_test)

    # Učitavanje prethodno istreniranog modela
    model = FashionCNN(
        conv_channels=(32, 64),
        fc_units=256,
        dropout=0.25
    ).to(device)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # Dobijanje verovatnoća za svaku klasu
    all_probabilities = []

    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            all_probabilities.extend(probabilities.cpu().numpy())

    y_prob = np.array(all_probabilities)
    y_true = np.asarray(y_test)

    # One-vs-Rest format za multiclass ROC i PR
    y_binary = label_binarize(y_true, classes=np.arange(10))

    # ROC krive
    plt.figure(figsize=(10, 8))

    roc_aucs = {}

    for i, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_binary[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        roc_aucs[class_name] = roc_auc

        plt.plot(
            fpr, tpr,
            label=f"{class_name} (AUC = {roc_auc:.3f})"
        )

    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Fashion MNIST")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROC_PATH, dpi=150)
    plt.close()

    # Precision-Recall krive
    plt.figure(figsize=(10, 8))

    pr_scores = {}

    for i, class_name in enumerate(CLASS_NAMES):
        precision, recall, _ = precision_recall_curve(
            y_binary[:, i], y_prob[:, i]
        )

        average_precision = average_precision_score(
            y_binary[:, i], y_prob[:, i]
        )

        pr_scores[class_name] = average_precision

        plt.plot(
            recall, precision,
            label=f"{class_name} (AP = {average_precision:.3f})"
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves - Fashion MNIST")
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PR_PATH, dpi=150)
    plt.close()

    # MLflow evidencija
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Fashion-MNIST-CNN")

    with mlflow.start_run(run_name="CNN_Large_FC_ROC_PR"):
        mlflow.log_param("configuration", "CNN_Large_FC")
        mlflow.log_param("evaluation_dataset", "Fashion-MNIST test")
        mlflow.log_param("method", "One-vs-Rest")

        mlflow.log_metric("roc_auc_macro", np.mean(list(roc_aucs.values())))
        mlflow.log_metric("average_precision_macro", np.mean(list(pr_scores.values())))

        mlflow.log_artifact(str(ROC_PATH))
        mlflow.log_artifact(str(PR_PATH))

        for class_name in CLASS_NAMES:
            safe_name = class_name.replace("/", "_").replace(" ", "_")
            mlflow.log_metric(f"roc_auc_{safe_name}", roc_aucs[class_name])
            mlflow.log_metric(f"average_precision_{safe_name}", pr_scores[class_name])

    print("ROC i Precision-Recall krive su uspešno kreirane!")
    print(f"ROC grafik: {ROC_PATH}")
    print(f"PR grafik: {PR_PATH}")
    print(f"Macro ROC-AUC: {np.mean(list(roc_aucs.values())):.4f}")
    print(f"Macro Average Precision: {np.mean(list(pr_scores.values())):.4f}")


if __name__ == "__main__":
    main()
