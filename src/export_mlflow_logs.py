
import csv
import mlflow

from pathlib import Path
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = RESULTS_DIR / "mlflow_metrics_history.csv"
PARAMS_PATH = RESULTS_DIR / "mlflow_run_parameters.csv"

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

experiment = client.get_experiment_by_name("Fashion-MNIST-CNN")

if experiment is None:
    raise ValueError("MLflow eksperiment nije pronađen.")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    max_results=1000
)

metrics_rows = []
params_rows = []

for run in runs:

    run_id = run.info.run_id
    run_name = run.data.tags.get(
        "mlflow.runName",
        "Unnamed run"
    )

    # Izvoz hiperparametara.
    for parameter, value in run.data.params.items():

        params_rows.append({
            "run_name": run_name,
            "run_id": run_id,
            "parameter": parameter,
            "value": value
        })

    # Izvoz istorije svih metrika po epohama i foldovima.
    for metric_name in run.data.metrics:

        history = client.get_metric_history(
            run_id,
            metric_name
        )

        for metric in history:

            metrics_rows.append({
                "run_name": run_name,
                "run_id": run_id,
                "metric": metric_name,
                "value": metric.value,
                "step": metric.step,
                "timestamp": metric.timestamp
            })


# Čuvanje istorije metrika.
if metrics_rows:

    with open(
        METRICS_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=metrics_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(metrics_rows)


# Čuvanje hiperparametara.
if params_rows:

    with open(
        PARAMS_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=params_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(params_rows)


print("\nMLflow logovi su uspešno izvezeni!")
print("-----------------------------------")
print(f"Broj eksperimenata (run-ova): {len(runs)}")
print(f"Broj zapisa metrika: {len(metrics_rows)}")
print(f"Broj zapisa parametara: {len(params_rows)}")
print(f"\nMetrike: {METRICS_PATH}")
print(f"Parametri: {PARAMS_PATH}")
