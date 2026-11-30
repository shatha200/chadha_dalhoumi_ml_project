import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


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
        X, y, test_size=0.2, random_state=1
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, "scaler.joblib")
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Train a RandomForest model."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Evaluate the model (accuracy)."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def predict(features):
    """Predict with the saved model."""
    model = joblib.load("model.joblib")
    prediction = model.predict(features)
    return prediction


def save_model(model, model_path="model.joblib"):
    """Save the model with joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Load a saved model."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model
