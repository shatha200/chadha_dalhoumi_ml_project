"""Tests unitaires de model_pipeline.py (cas normal + cas limites)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import (
    evaluate_model,
    load_data,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def make_dataframe(rows=200):
    """Construit un faux jeu de donnees au format de Churn_Modelling.csv."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "RowNumber": np.arange(rows),
            "CustomerId": np.arange(rows) + 1000,
            "Surname": ["Name"] * rows,
            "CreditScore": rng.integers(350, 850, rows),
            "Geography": rng.choice(["France", "Spain", "Germany"], rows),
            "Gender": rng.choice(["Male", "Female"], rows),
            "Age": rng.integers(18, 80, rows),
            "Tenure": rng.integers(0, 10, rows),
            "Balance": rng.random(rows) * 100000,
            "NumOfProducts": rng.integers(1, 4, rows),
            "HasCrCard": rng.integers(0, 2, rows),
            "IsActiveMember": rng.integers(0, 2, rows),
            "EstimatedSalary": rng.random(rows) * 100000,
            "Exited": rng.integers(0, 2, rows),
        }
    )


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Travaille dans un dossier temporaire (scaler/modele ne polluent rien)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def prepared(workdir):
    return prepare_data(make_dataframe())


@pytest.fixture
def trained(prepared):
    return train_model(prepared[0], prepared[2])


# ------------------------- load_data -------------------------


def test_load_data_normal(workdir):
    path = workdir / "churn.csv"
    make_dataframe().to_csv(path, index=False)
    data = load_data(str(path))
    assert data.shape == (200, 14)
    assert "Exited" in data.columns


def test_load_data_missing_file(workdir):
    with pytest.raises(FileNotFoundError):
        load_data(str(workdir / "absent.csv"))


# ------------------------ prepare_data ------------------------


def test_prepare_data_normal(workdir):
    x_train, x_test, y_train, y_test = prepare_data(make_dataframe())
    assert x_train.shape == (160, 9)  # 80 % de 200 lignes, 9 variables
    assert x_test.shape == (40, 9)
    assert len(y_train) == 160 and len(y_test) == 40
    assert (workdir / "scaler.joblib").exists()
    assert abs(x_train.mean()) < 1e-6  # donnees centrees par le scaler


def test_prepare_data_none_loads_default_csv(workdir):
    make_dataframe().to_csv("Churn_Modelling.csv", index=False)
    x_train, x_test, _, _ = prepare_data(None)
    assert len(x_train) + len(x_test) == 200


def test_prepare_data_drops_missing_values(workdir):
    data = make_dataframe()
    data.loc[:9, "Age"] = np.nan  # 10 lignes incompletes
    x_train, x_test, _, _ = prepare_data(data)
    assert len(x_train) + len(x_test) == 190


def test_prepare_data_missing_column(workdir):
    with pytest.raises(KeyError):
        prepare_data(make_dataframe().drop(columns=["Gender"]))


# ------------------------- train_model -------------------------


def test_train_model_normal(prepared):
    x_train, x_test, y_train, _ = prepared
    model = train_model(x_train, y_train)
    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 100
    assert len(model.predict(x_test)) == len(x_test)


def test_train_model_length_mismatch(prepared):
    x_train, _, y_train, _ = prepared
    with pytest.raises(ValueError):
        train_model(x_train, y_train[:-5])


def test_train_model_empty_data():
    with pytest.raises(ValueError):
        train_model(np.empty((0, 9)), [])


# ------------------------ evaluate_model ------------------------


def test_evaluate_model_normal(trained, prepared):
    _, x_test, _, y_test = prepared
    assert 0.0 <= evaluate_model(trained, x_test, y_test) <= 1.0


class FixedModel:
    """Faux modele qui retourne toujours les predictions donnees."""

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, _features):
        return self.predictions


def test_evaluate_model_perfect_and_worst():
    y_true = np.array([0, 1, 1, 0])
    assert evaluate_model(FixedModel(y_true), None, y_true) == 1.0
    assert evaluate_model(FixedModel(1 - y_true), None, y_true) == 0.0


def test_evaluate_model_empty_test_set(trained):
    with pytest.raises(ValueError):
        evaluate_model(trained, np.empty((0, 9)), [])


# --------------------- save_model / load_model ---------------------


def test_save_and_load_model_roundtrip(trained, prepared, workdir):
    path = str(workdir / "m.joblib")
    save_model(trained, path)
    loaded = load_model(path)
    x_test = prepared[1]
    assert (loaded.predict(x_test) == trained.predict(x_test)).all()


def test_save_model_invalid_directory(trained, workdir):
    with pytest.raises(OSError):
        save_model(trained, str(workdir / "no_such_dir" / "m.joblib"))


def test_load_model_missing_file(workdir):
    with pytest.raises(FileNotFoundError):
        load_model(str(workdir / "absent.joblib"))


# ----------------------------- predict -----------------------------


def test_predict_normal(trained, prepared):
    save_model(trained)  # model.joblib dans le dossier temporaire
    x_test = prepared[1]
    predictions = predict(x_test)
    assert len(predictions) == len(x_test)
    assert set(predictions) <= {0, 1}


def test_predict_missing_model(workdir):
    with pytest.raises(FileNotFoundError):
        predict(np.zeros((2, 9)))


def test_predict_wrong_feature_count(trained):
    save_model(trained)
    with pytest.raises(ValueError):
        predict(np.zeros((2, 3)))
