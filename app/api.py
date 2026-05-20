import joblib
import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, FileResponse
from pydantic import BaseModel
from prometheus_client import Gauge, Counter, generate_latest, CONTENT_TYPE_LATEST

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
DRIFT_LOG_PATH = os.path.join(DATA_DIR, "drift_log.csv")
DRIFT_REPORT_PATH = os.path.join(DATA_DIR, "drift_report.html")

app = FastAPI(title="Weather Drift Detector API", version="1.0.0")

# Prometheus metrics
DRIFT_KS_STAT = Gauge("weather_drift_ks_stat", "KS drift statistic for predicted temperature")
DRIFT_P_VALUE = Gauge("weather_drift_p_value", "P-value from KS drift test")
IS_DRIFTING = Gauge("weather_is_drifting", "1 if drift detected, 0 otherwise")
PREDICTIONS_TOTAL = Counter("weather_predictions_total", "Total number of predictions served")


class PredictRequest(BaseModel):
    humidity: float
    windspeed: float
    apparent_temp: float


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=503, detail="Model not trained yet. Run train_model.py first.")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_exists": os.path.exists(MODEL_PATH)}


@app.post("/predict")
def predict(req: PredictRequest):
    model = load_model()
    features = [[req.humidity, req.windspeed, req.apparent_temp]]
    pred = model.predict(features)[0]
    PREDICTIONS_TOTAL.inc()
    return {
        "predicted_temp_c": round(float(pred), 2),
        "inputs": req.dict()
    }


@app.get("/drift/status")
def drift_status():
    """Return the latest drift check result."""
    if not os.path.exists(DRIFT_LOG_PATH):
        return {"message": "No drift checks run yet. Run drift_detector.py first."}

    df = pd.read_csv(DRIFT_LOG_PATH)
    if df.empty:
        return {"message": "Drift log is empty."}

    latest = df.iloc[-1].to_dict()

    # Update Prometheus gauges with latest values
    if latest.get("primary_ks_stat") is not None:
        DRIFT_KS_STAT.set(float(latest["primary_ks_stat"]))
    if latest.get("primary_p_value") is not None:
        DRIFT_P_VALUE.set(float(latest["primary_p_value"]))
    IS_DRIFTING.set(1 if latest.get("is_drifting") else 0)

    return latest


@app.get("/drift/report")
def drift_report():
    """Serve the latest Evidently HTML drift report."""
    if not os.path.exists(DRIFT_REPORT_PATH):
        raise HTTPException(status_code=404, detail="No drift report yet. Run drift_detector.py first.")
    return FileResponse(DRIFT_REPORT_PATH, media_type="text/html")


@app.get("/drift/history")
def drift_history():
    """Return full drift check history."""
    if not os.path.exists(DRIFT_LOG_PATH):
        return []
    df = pd.read_csv(DRIFT_LOG_PATH)
    return df.to_dict(orient="records")


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus scrape endpoint."""
    # Refresh gauges from latest drift log before serving
    try:
        if os.path.exists(DRIFT_LOG_PATH):
            df = pd.read_csv(DRIFT_LOG_PATH)
            if not df.empty:
                latest = df.iloc[-1]
                DRIFT_KS_STAT.set(float(latest.get("primary_ks_stat", 0)))
                DRIFT_P_VALUE.set(float(latest.get("primary_p_value", 1)))
                IS_DRIFTING.set(1 if latest.get("is_drifting") else 0)
    except Exception:
        pass
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
