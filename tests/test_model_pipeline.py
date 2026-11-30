"""Tests unitaires pour model_pipeline."""

import numpy as np
import pandas as pd
import pytest

import model_pipeline as mp


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 100
    return pd.DataFrame(
        {
            "RowNumber": range(n),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["X"] * n,
            "CreditScore": rng.integers(300, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.random(n) * 100000,
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.random(n) * 100000,
            "Exited": rng.integers(0, 2, n),
        }
    )


def test_load_data(df, tmp_path):
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    loaded = mp.load_data(str(path))
    assert loaded.shape == df.shape


def test_prepare_data_shapes(df, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # scaler.joblib goes to tmp_path
    x_train, x_test, y_train, y_test = mp.prepare_data(df)
    assert len(x_train) == 80 and len(x_test) == 20
    assert len(y_train) == 80 and len(y_test) == 20
    assert x_train.shape[1] == x_test.shape[1]
    assert (tmp_path / "scaler.joblib").exists()


def test_train_evaluate(df, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x_train, x_test, y_train, y_test = mp.prepare_data(df)
    model = mp.train_model(x_train, y_train)
    acc = mp.evaluate_model(model, x_test, y_test)
    assert 0.0 <= acc <= 1.0


def test_save_load_predict(df, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x_train, x_test, y_train, _ = mp.prepare_data(df)
    model = mp.train_model(x_train, y_train)
    mp.save_model(model)
    loaded = mp.load_model()
    assert loaded.n_estimators == 100
    preds = mp.predict(x_test)
    assert len(preds) == len(x_test)
    assert set(preds) <= {0, 1}
