import os
import shutil
import subprocess  # nosec B404
import tempfile

import joblib
import matplotlib

matplotlib.use("Agg")  # no screen on the VM

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.sklearn import SERIALIZATION_FORMAT_CLOUDPICKLE  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402

# -------- MLflow configuration --------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "churn-prediction"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

TEST_SIZE = 0.2
RANDOM_STATE = 1
# Column order after prepare_data (same as FEATURE_ORDER in app.py)
FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def setup_mlflow():
    """Select the experiment (called only when a run is needed)."""
    mlflow.set_experiment(EXPERIMENT_NAME)


def get_git_commit():
    """Return the short hash of the current commit, or 'unknown'."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    try:
        result = subprocess.run(  # nosec B603
            [git, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown"


def load_data(data_path="Churn_Modelling.csv"):
    """Load the CSV file and return a DataFrame."""
    data = pd.read_csv(data_path)
    print(
        f"Data loaded from {data_path}: {data.shape[0]} rows, {data.shape[1]} columns"
    )
    return data


def prepare_data(data):
    """Preprocess and split the data. If no DataFrame is given, load_data() is called."""
    if data is None:
        data = load_data()
    encoder = LabelEncoder()
    data = data.drop(["Surname", "Geography"], axis=1)
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, "scaler.joblib")
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(
    x_train,
    y_train,
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
):
    """Train a RandomForest model and log params, tags and model in MLflow."""
    setup_mlflow()
    run_name = f"rf-{n_estimators}-arbres-depth-{max_depth}-split-{min_samples_split}"

    with mlflow.start_run(run_name=run_name) as run:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=RANDOM_STATE,
        )
        model.fit(x_train, y_train)

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "n_train_rows": len(x_train),
                "n_features": len(FEATURE_COLUMNS),
            }
        )
        mlflow.set_tags(
            {
                "author": "chadha",
                "model_name": "RandomForestClassifier",
                "git_commit": get_git_commit(),
            }
        )

        input_example = pd.DataFrame(x_train[:5], columns=FEATURE_COLUMNS)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format=SERIALIZATION_FORMAT_CLOUDPICKLE,
            input_example=input_example,
        )

        # evaluate_model reopens this run to log the metrics in the same place
        model.mlflow_run_id = run.info.run_id
        print(f"MLflow run: {run.info.run_id}")

    return model


def evaluate_model(model, x_test, y_test):
    """Evaluate the model and log metrics + confusion matrix in the training run."""
    setup_mlflow()
    y_pred = model.predict(x_test)

    roc_auc = 0.0
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(x_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc,
    }

    run_id = getattr(model, "mlflow_run_id", None)
    if run_id:
        run_context = mlflow.start_run(run_id=run_id)
    else:
        run_context = mlflow.start_run(run_name="evaluation")

    with run_context:
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "confusion_matrix.png")
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
            plt.title("Matrice de confusion")
            plt.savefig(path, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(path)

    print(f"Accuracy: {metrics['accuracy']}")
    return metrics["accuracy"]


def predict(features, model=None):
    """Predict with the given model, or the saved model if none is given."""
    if model is None:
        model = joblib.load("model.joblib")
    return model.predict(features)


def save_model(model, model_path="model.joblib"):
    """Save the model with joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Load a saved model."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def retrain(
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
    data_path="Churn_Modelling.csv",
    model_path="model.joblib",
):
    """Retrain the model with new hyperparameters and save it.

    The saved model (and scaler.joblib, rewritten by prepare_data) is only
    replaced once training and evaluation have succeeded.
    Return (model, accuracy).
    """
    data = load_data(data_path)
    x_train, x_test, y_train, y_test = prepare_data(data)
    model = train_model(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
    )
    accuracy = evaluate_model(model, x_test, y_test)
    save_model(model, model_path)
    return model, accuracy
