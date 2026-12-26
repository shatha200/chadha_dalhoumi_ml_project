import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd
from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_data,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

# Dossier du projet (modifiable avec la variable d'environnement PROJECT_DIR)
PROJECT_DIR = Path(os.getenv("PROJECT_DIR", Path(__file__).resolve().parent))
# Adresse du serveur MLflow
MLFLOW_URL = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
# Les etapes qualite et securite ne scannent que ces fichiers
FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "streamlit_app.py",
]


def run_command(*args):
    """Lance 'python -m <args>' dans le dossier du projet (erreur si echec)."""
    subprocess.run(
        [sys.executable, "-m", *args],
        cwd=PROJECT_DIR,
        check=True,
    )


def mlflow_is_up():
    """Retourne True si le serveur MLflow repond sur /health."""
    try:
        with urllib.request.urlopen(  # nosec B310
            f"{MLFLOW_URL}/health", timeout=2
        ) as response:
            return response.status == 200
    except Exception:
        return False


# -------- TASKS : projet et dependances --------


@task(name="Recuperer le projet depuis GitHub", retries=1, retry_delay_seconds=10)
def git_pull_task():
    git_executable = shutil.which("git")
    if git_executable is None or not (PROJECT_DIR / ".git").exists():
        print("Pas de depot Git : etape ignoree.")
        return

    result = subprocess.run(  # nosec B603
        [git_executable, "pull", "--ff-only", "origin", "main"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        print("Projet GitHub mis a jour.")
    else:
        print(f"git pull ignore (code {result.returncode}) : {result.stderr.strip()}")


@task(name="Installer les dependances")
def install_dependencies():
    run_command("pip", "install", "-r", "requirements.txt")


# -------- TASKS : suivi du code --------


@task(name="Formatage du code")
def format_task():
    run_command("black", *FILES)


@task(name="Qualite du code")
def quality_task():
    run_command("flake8", "--max-line-length=100", *FILES)


@task(name="Securite du code")
def security_task():
    run_command("bandit", "-q", "-s", "B404,B603", *FILES)


@task(name="Tests unitaires")
def unit_test_task():
    run_command("pytest", "-q", "test_model_pipeline.py")


# -------- TASKS : MLflow --------


@task(name="Demarrer MLflow")
def start_mlflow_task():
    """Demarre le serveur MLflow en arriere-plan (ne bloque pas)."""
    if mlflow_is_up():
        print("MLflow tourne deja.")
        return

    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--host",
        "0.0.0.0",  # nosec B104
        "--port",
        "5000",
    ]
    with open(PROJECT_DIR / "mlflow.log", "a") as log:
        subprocess.Popen(  # nosec B603
            cmd,
            cwd=PROJECT_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # le serveur survit a la fin du flow
        )

    # Attente que le serveur reponde (30 s maximum)
    for _ in range(30):
        if mlflow_is_up():
            print(f"MLflow pret sur {MLFLOW_URL}")
            return
        time.sleep(1)
    raise RuntimeError("MLflow n'a pas demarre, voir mlflow.log")


@task(name="Arreter MLflow")
def stop_mlflow_task():
    """Arrete le serveur MLflow (les runs restent dans mlflow.db)."""
    pkill = shutil.which("pkill")
    if pkill is None:
        raise RuntimeError("pkill introuvable.")
    subprocess.run([pkill, "-f", "mlflow server"], check=False)  # nosec B603
    print("MLflow arrete.")


# -------- TASKS : donnees et modele --------


@task(name="Preparer les donnees")
def prepare_task():
    data = load_data()
    return prepare_data(data)


@task(name="Entrainer le modele")
def train_task(x_train, y_train, n_estimators=100, max_depth=None):
    return train_model(x_train, y_train, n_estimators, max_depth)


@task(name="Sauvegarder le modele")
def save_task(model):
    save_model(model)


@task(name="Charger le modele")
def load_task():
    return load_model()


@task(name="Evaluer le modele")
def evaluate_task(model, x_test, y_test):
    return evaluate_model(model, x_test, y_test)


@task(name="Predire")
def predict_task(x_test):
    predictions = predict(x_test)
    pd.DataFrame({"prediction": predictions}).to_csv("predictions.csv", index=False)
    print(f"{len(predictions)} predictions ecrites dans predictions.csv")
    return predictions


@task(name="Nettoyer")
def clean_task():
    for name in [
        "model.joblib",
        "scaler.joblib",
        "predictions.csv",
        "last_run_id.txt",
        "confusion_matrix.png",
    ]:
        path = PROJECT_DIR / name
        if path.exists():
            path.unlink()
            print(f"Supprime : {name}")
    for folder in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(PROJECT_DIR / folder, ignore_errors=True)


# -------- TASKS : API et interface --------


@task(name="Demarrer l'API")
def start_api():
    """Demarre le serveur FastAPI (bloque jusqu'a Ctrl+C)."""
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        "0.0.0.0",  # nosec B104
        "--port",
        "8000",
    ]
    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)  # nosec B603


@task(name="Demarrer Streamlit")
def start_ui():
    """Demarre l'interface Streamlit (bloque jusqu'a Ctrl+C)."""
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        "8501",
        "--server.headless",
        "true",
    ]
    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)  # nosec B603


@task(name="Demarrer API + Streamlit")
def start_api_and_ui():
    """Demarre FastAPI et Streamlit ensemble ; arrete tout a la fin."""
    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        "0.0.0.0",  # nosec B104
        "--port",
        "8000",
    ]
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        "8501",
        "--server.headless",
        "true",
    ]
    processes = [
        subprocess.Popen(api_cmd, cwd=PROJECT_DIR),  # nosec B603
        subprocess.Popen(ui_cmd, cwd=PROJECT_DIR),  # nosec B603
    ]
    try:
        # Bloque tant que les deux services tournent ; si l'un s'arrete, on arrete l'autre
        while all(proc.poll() is None for proc in processes):
            time.sleep(2)
        raise RuntimeError("Un des services (API ou Streamlit) s'est arrete")
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()


# -------- FLOWS --------


@flow(name="install")
def install_flow():
    git_pull_task()
    install_dependencies()


@flow(name="code")
def code_flow():
    git_pull_task()
    format_task()
    quality_task()
    security_task()
    start_mlflow_task()
    unit_test_task()


@flow(name="mlflow")
def mlflow_flow():
    """Demarre le serveur MLflow en arriere-plan."""
    start_mlflow_task()


@flow(name="mlflow-stop")
def mlflow_stop_flow():
    """Arrete le serveur MLflow."""
    stop_mlflow_task()


@flow(name="train")
def train_flow(n_estimators: int = 100, max_depth: Optional[int] = None):
    git_pull_task()
    start_mlflow_task()
    x_train, _, y_train, _ = prepare_task()
    model = train_task(x_train, y_train, n_estimators, max_depth)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    git_pull_task()
    start_mlflow_task()
    _, x_test, _, y_test = prepare_task()
    model = load_task()
    return evaluate_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    git_pull_task()
    _, x_test, _, _ = prepare_task()
    predict_task(x_test)


@flow(name="clean")
def clean_flow():
    git_pull_task()
    clean_task()


@flow(name="api")
def api_flow():
    start_api()


@flow(name="ui")
def ui_flow():
    start_ui()


@flow(name="app")
def app_flow():
    """Lance l'API (port 8000) et l'interface Streamlit (port 8501)."""
    start_api_and_ui()


@flow(name="all")
def all_flow(n_estimators: int = 100, max_depth: Optional[int] = None):
    # Etape 1 : recuperation du projet Git
    git_pull_task()
    # Etape 2 : dependances
    install_dependencies()
    # Etape 3 : serveur MLflow (les tests et l'entrainement l'utilisent)
    start_mlflow_task()
    # Etape 4 : formatage, qualite, securite, tests unitaires
    format_task()
    quality_task()
    security_task()
    unit_test_task()
    # Etape 5 : preparation des donnees
    x_train, x_test, y_train, y_test = prepare_task()
    # Etape 6 : entrainement (un run MLflow)
    model = train_task(x_train, y_train, n_estimators, max_depth)
    # Etape 7 : sauvegarde
    save_task(model)
    # Etape 8 : evaluation (metriques ajoutees au meme run)
    return evaluate_task(model, x_test, y_test)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
    "api": api_flow,
    "ui": ui_flow,
    "app": app_flow,
    "mlflow": mlflow_flow,
    "mlflow-stop": mlflow_stop_flow,
}

# Flows qui acceptent des hyperparametres en ligne de commande
TRAIN_FLOWS = {"all", "train", "entrainement"}


# -------- MAIN --------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=sorted(FLOWS), required=True)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    args = parser.parse_args()

    if args.flow in TRAIN_FLOWS:
        FLOWS[args.flow](n_estimators=args.n_estimators, max_depth=args.max_depth)
    else:
        FLOWS[args.flow]()
