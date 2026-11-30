import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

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
# Adresse du depot Git distant, utilisee seulement si le projet n'est pas encore clone
REPO_URL = os.getenv("REPO_URL", "")
# Les etapes qualite et securite ne scannent que ces 3 fichiers
FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


def run_command(*args):
    """Lance 'python -m <args>' dans le dossier du projet (erreur si echec)."""
    subprocess.run(
        [sys.executable, "-m", *args],
        cwd=PROJECT_DIR,
        check=True,
    )


# -------- TASKS : projet et dependances --------


@task(name="Recuperer le projet depuis GitHub", retries=1, retry_delay_seconds=10)
def git_pull_task():
    git_executable = shutil.which("git")
    if git_executable is None:
        raise RuntimeError("Git n'est pas installe.")

    if (PROJECT_DIR / ".git").exists():
        # Projet deja present : mise a jour
        subprocess.run(
            [git_executable, "pull", "--ff-only", "origin", "main"],
            cwd=PROJECT_DIR,
            check=True,
        )
        print("Projet GitHub mis a jour.")
    elif REPO_URL:
        # Projet absent : clonage
        subprocess.run(
            [git_executable, "clone", REPO_URL, str(PROJECT_DIR)],
            check=True,
        )
        print("Projet GitHub clone.")
    else:
        print("Pas de depot Git ni de REPO_URL : etape ignoree.")

    # Les chemins relatifs (CSV, modele) partent ensuite du dossier du projet
    os.chdir(PROJECT_DIR)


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


# -------- TASKS : donnees et modele --------


@task(name="Preparer les donnees")
def prepare_task():
    data = load_data()
    return prepare_data(data)


@task(name="Entrainer le modele")
def train_task(x_train, y_train):
    return train_model(x_train, y_train)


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
    for name in ["model.joblib", "scaler.joblib", "predictions.csv"]:
        path = PROJECT_DIR / name
        if path.exists():
            path.unlink()
            print(f"Supprime : {name}")
    for folder in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(PROJECT_DIR / folder, ignore_errors=True)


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
    unit_test_task()


@flow(name="train")
def train_flow():
    git_pull_task()
    x_train, _, y_train, _ = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    git_pull_task()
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


@flow(name="all")
def all_flow():
    # Etape 1 : recuperation du projet Git
    git_pull_task()
    # Etape 2 : dependances
    install_dependencies()
    # Etape 3 : formatage, qualite, securite, tests unitaires
    format_task()
    quality_task()
    security_task()
    unit_test_task()
    # Etape 4 : preparation des donnees
    x_train, x_test, y_train, y_test = prepare_task()
    # Etape 5 : entrainement
    model = train_task(x_train, y_train)
    # Etape 6 : sauvegarde
    save_task(model)
    # Etape 7 : evaluation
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
}


# -------- MAIN --------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=sorted(FLOWS), required=True)
    args = parser.parse_args()
    FLOWS[args.flow]()
