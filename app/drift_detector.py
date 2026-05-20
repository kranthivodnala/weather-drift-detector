import pandas as pd
import numpy as np
import os
from scipy import stats
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
REFERENCE_PATH = os.path.join(DATA_DIR, "reference_data.csv")
PREDICTIONS_PATH = os.path.join(DATA_DIR, "predictions_log.csv")
DRIFT_LOG_PATH = os.path.join(DATA_DIR, "drift_log.csv")
DRIFT_REPORT_PATH = os.path.join(DATA_DIR, "drift_report.html")

DRIFT_THRESHOLD = 0.05          # p-value below this = drift detected
FEATURE_DRIFT_THRESHOLD = 0.10  # for individual feature monitoring

MONITOR_COLUMNS = ["predicted_temp", "prediction_error", "humidity", "windspeed"]


def load_reference():
    if not os.path.exists(REFERENCE_PATH):
        raise FileNotFoundError("Reference data not found. Run train_model.py first.")
    return pd.read_csv(REFERENCE_PATH)


def load_current(n_recent=48):
    """Load the most recent N rows of predictions as the current window."""
    if not os.path.exists(PREDICTIONS_PATH):
        raise FileNotFoundError("Predictions log not found. Run predict.py first.")
    df = pd.read_csv(PREDICTIONS_PATH)
    return df.tail(n_recent)


def run_ks_test(reference: pd.DataFrame, current: pd.DataFrame, column: str):
    """Run Kolmogorov-Smirnov test on a single column."""
    ref_vals = reference[column].dropna()
    cur_vals = current[column].dropna()

    if len(ref_vals) < 5 or len(cur_vals) < 5:
        return {"column": column, "ks_stat": None, "p_value": None, "drifted": False, "reason": "insufficient data"}

    ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
    drifted = p_value < DRIFT_THRESHOLD

    return {
        "column": column,
        "ks_stat": round(float(ks_stat), 4),
        "p_value": round(float(p_value), 4),
        "drifted": drifted,
    }


def generate_evidently_report(reference: pd.DataFrame, current: pd.DataFrame):
    """Generate a full HTML drift report using Evidently."""
    try:
        from evidently.report import Report
        from evidently.metrics import DataDriftPreset

        cols = [c for c in MONITOR_COLUMNS if c in reference.columns and c in current.columns]
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference[cols],
            current_data=current[cols]
        )
        report.save_html(DRIFT_REPORT_PATH)
        print(f"[drift] Evidently report saved to {DRIFT_REPORT_PATH}")
    except Exception as e:
        print(f"[drift] Evidently report skipped: {e}")


def check_drift(reference: pd.DataFrame = None, current: pd.DataFrame = None):
    """
    Main drift check. Returns a dict with overall drift verdict + per-column details.
    This is the function called by the scheduler — if is_drifting=True, alert fires.
    """
    if reference is None:
        reference = load_reference()
    if current is None:
        current = load_current()

    cols = [c for c in MONITOR_COLUMNS if c in reference.columns and c in current.columns]

    results = []
    for col in cols:
        result = run_ks_test(reference, current, col)
        results.append(result)
        status = "DRIFT" if result["drifted"] else "ok"
        print(f"[drift] {col}: KS={result['ks_stat']} p={result['p_value']} [{status}]")

    # Overall drift = any monitored column drifted
    drifted_cols = [r["column"] for r in results if r.get("drifted")]
    is_drifting = len(drifted_cols) > 0

    # Primary signal: prediction error drift (most important for alerting)
    primary = next((r for r in results if r["column"] == "predicted_temp"), results[0])

    summary = {
        "checked_at": datetime.utcnow().isoformat(),
        "is_drifting": is_drifting,
        "drifted_columns": drifted_cols,
        "primary_ks_stat": primary["ks_stat"],
        "primary_p_value": primary["p_value"],
        "reference_rows": len(reference),
        "current_rows": len(current),
        "details": results,
    }

    # Log drift check result
    os.makedirs(DATA_DIR, exist_ok=True)
    log_row = pd.DataFrame([{
        "checked_at": summary["checked_at"],
        "is_drifting": is_drifting,
        "drifted_columns": str(drifted_cols),
        "primary_ks_stat": primary["ks_stat"],
        "primary_p_value": primary["p_value"],
    }])

    if os.path.exists(DRIFT_LOG_PATH):
        log_row.to_csv(DRIFT_LOG_PATH, mode="a", header=False, index=False)
    else:
        log_row.to_csv(DRIFT_LOG_PATH, index=False)

    # Generate Evidently HTML report
    generate_evidently_report(reference, current)

    return summary


if __name__ == "__main__":
    result = check_drift()
    print("\n=== Drift Summary ===")
    print(f"Is drifting:      {result['is_drifting']}")
    print(f"Drifted columns:  {result['drifted_columns']}")
    print(f"Primary KS stat:  {result['primary_ks_stat']}")
    print(f"Primary p-value:  {result['primary_p_value']}")
    print(f"Threshold:        {DRIFT_THRESHOLD}")
