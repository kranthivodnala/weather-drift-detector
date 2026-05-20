import joblib
import pandas as pd
import os
from datetime import datetime
from fetch_weather import fetch_weather, save_to_log

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
PREDICTIONS_PATH = os.path.join(DATA_DIR, "predictions_log.csv")

FEATURES = ["humidity", "windspeed", "apparent_temp"]
TARGET = "temperature_2m"


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train_model.py first."
        )
    return joblib.load(MODEL_PATH)


def predict(df: pd.DataFrame = None):
    """Fetch latest weather, run predictions, log results."""
    model = load_model()

    if df is None:
        print("[predict] Fetching live weather data...")
        df = fetch_weather()
        save_to_log(df)

    df = df.dropna(subset=FEATURES)
    X = df[FEATURES]

    df["predicted_temp"] = model.predict(X)
    df["prediction_error"] = df[TARGET] - df["predicted_temp"]
    df["predicted_at"] = datetime.utcnow().isoformat()

    # Log predictions
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(PREDICTIONS_PATH):
        df.to_csv(PREDICTIONS_PATH, mode="a", header=False, index=False)
    else:
        df.to_csv(PREDICTIONS_PATH, index=False)

    avg_error = df["prediction_error"].abs().mean()
    print(f"[predict] {len(df)} predictions logged. Avg abs error: {avg_error:.2f}°C")
    return df


if __name__ == "__main__":
    result = predict()
    print(result[["time", "temperature_2m", "predicted_temp", "prediction_error"]].tail(10).to_string())
