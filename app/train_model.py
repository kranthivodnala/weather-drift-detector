import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from fetch_weather import fetch_weather, save_to_log

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
REFERENCE_PATH = os.path.join(DATA_DIR, "reference_data.csv")

FEATURES = ["humidity", "windspeed", "apparent_temp"]
TARGET = "temperature_2m"

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("weather-drift-detector")


def prepare_data(df: pd.DataFrame):
    df = df.dropna(subset=FEATURES + [TARGET])
    X = df[FEATURES]
    y = df[TARGET]
    return X, y


def train(df: pd.DataFrame = None):
    os.makedirs(DATA_DIR, exist_ok=True)

    if df is None:
        print("[train] Fetching fresh weather data...")
        df = fetch_weather()
        save_to_log(df)

    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run(run_name="weather-lr-train"):
        model = LinearRegression()
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        mlflow.log_params({"features": FEATURES, "model": "LinearRegression"})
        mlflow.log_metrics({"mae": round(mae, 4), "r2": round(r2, 4)})
        mlflow.sklearn.log_model(model, "model")

        print(f"[train] MAE: {mae:.4f} | R2: {r2:.4f}")

    # Save model locally for fast loading
    joblib.dump(model, MODEL_PATH)
    print(f"[train] Model saved to {MODEL_PATH}")

    # Save reference data — this is the baseline the drift detector compares against
    reference = df.copy()
    reference["predicted_temp"] = model.predict(X)
    reference["prediction_error"] = reference[TARGET] - reference["predicted_temp"]
    reference.to_csv(REFERENCE_PATH, index=False)
    print(f"[train] Reference data saved to {REFERENCE_PATH} ({len(reference)} rows)")

    return model


if __name__ == "__main__":
    model = train()
    print(f"[train] Done. Coefficients: {dict(zip(FEATURES, model.coef_))}")
