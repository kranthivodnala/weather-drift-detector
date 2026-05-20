import os
import pandas as pd
from pathlib import Path
from datetime import datetime
from twilio.rest import Client
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

TWILIO_WHATSAPP_FROM = "whatsapp:+14155238886"

# Thresholds
PREDICTION_ERROR_THRESHOLD_C = 5.0   # alert if MAE exceeds this (degrees Celsius)
DRIFT_P_VALUE_THRESHOLD = 0.05        # alert if p-value drops below this


def _get_twilio_client():
    account_sid = os.environ.get("TWILIO_ACCOUNT_SID")
    auth_token = os.environ.get("TWILIO_AUTH_TOKEN")
    your_phone = os.environ.get("YOUR_PHONE")

    if not all([account_sid, auth_token, your_phone]):
        print("[alert] ERROR: Missing Twilio env vars. Check your .env file.")
        return None, None

    return Client(account_sid, auth_token), your_phone


def send_whatsapp_alert(drift_result: dict, alert_type: str = "Distribution Drift"):
    """Send a WhatsApp alert. Works for both drift and prediction error alerts."""
    client, your_phone = _get_twilio_client()
    if not client:
        return False

    checked_at = drift_result.get("checked_at", datetime.utcnow().isoformat())

    if alert_type == "High Prediction Error":
        mae = drift_result.get("mae", "N/A")
        body = (
            f"Weather Model Alert: High Prediction Error\n"
            f"-------------------------------------------\n"
            f"Avg error (last 24h): {mae}C\n"
            f"Threshold:            {PREDICTION_ERROR_THRESHOLD_C}C\n"
            f"Checked at:           {checked_at} UTC\n\n"
            f"Model is making large errors on recent data.\n"
            f"Action: Check data quality or retrain the model."
        )
    else:
        drifted = ", ".join(drift_result.get("drifted_columns", [])) or "prediction distribution"
        ks = drift_result.get("primary_ks_stat", "N/A")
        pval = drift_result.get("primary_p_value", "N/A")
        body = (
            f"Weather Model Alert: Distribution Drift\n"
            f"----------------------------------------\n"
            f"Drifted columns: {drifted}\n"
            f"KS Statistic:    {ks}\n"
            f"P-Value:         {pval} (threshold: {DRIFT_P_VALUE_THRESHOLD})\n"
            f"Checked at:      {checked_at} UTC\n\n"
            f"Predictions are shifting from the training distribution.\n"
            f"Action: Consider retraining with recent data."
        )

    try:
        message = client.messages.create(
            from_=TWILIO_WHATSAPP_FROM,
            to=f"whatsapp:{your_phone}",
            body=body
        )
        print(f"[alert] WhatsApp sent ({alert_type})! SID: {message.sid}")
        return True
    except Exception as e:
        print(f"[alert] Failed to send WhatsApp: {e}")
        return False


def check_prediction_error(predictions_df: pd.DataFrame = None):
    """
    Check if recent predictions are off by more than the threshold.
    Fires a WhatsApp alert if MAE over the last 24 hours exceeds PREDICTION_ERROR_THRESHOLD_C.
    """
    if predictions_df is None:
        data_dir = Path(__file__).parent.parent / "data"
        predictions_path = data_dir / "predictions_log.csv"
        if not predictions_path.exists():
            print("[alert] No predictions log found. Run predict.py first.")
            return None

        predictions_df = pd.read_csv(predictions_path)

    if predictions_df.empty or "prediction_error" not in predictions_df.columns:
        print("[alert] Predictions log empty or missing prediction_error column.")
        return None

    recent = predictions_df.tail(24)
    mae = round(recent["prediction_error"].abs().mean(), 2)
    max_error = round(recent["prediction_error"].abs().max(), 2)
    is_high_error = mae > PREDICTION_ERROR_THRESHOLD_C

    print(f"[alert] Prediction error check — MAE: {mae}C | Max: {max_error}C | Threshold: {PREDICTION_ERROR_THRESHOLD_C}C")

    result = {
        "checked_at": datetime.utcnow().isoformat(),
        "mae": mae,
        "max_error": max_error,
        "is_high_error": is_high_error,
        "rows_checked": len(recent),
    }

    if is_high_error:
        print(f"[alert] HIGH PREDICTION ERROR detected (MAE={mae}C > {PREDICTION_ERROR_THRESHOLD_C}C) — sending alert...")
        send_whatsapp_alert(result, alert_type="High Prediction Error")
    else:
        print(f"[alert] Prediction error within acceptable range.")

    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "error":
        # Test prediction error alert
        print("[alert] Testing High Prediction Error alert...")
        test_df = pd.DataFrame({
            "prediction_error": [6.5, 7.2, 5.8, 6.1, 8.0] * 5
        })
        check_prediction_error(test_df)

    else:
        # Test distribution drift alert (default)
        print("[alert] Testing Distribution Drift alert...")
        test_result = {
            "is_drifting": True,
            "drifted_columns": ["predicted_temp", "prediction_error"],
            "primary_ks_stat": 0.42,
            "primary_p_value": 0.003,
            "checked_at": datetime.utcnow().isoformat(),
        }
        success = send_whatsapp_alert(test_result, alert_type="Distribution Drift")
        if success:
            print("[alert] Check your WhatsApp!")
        else:
            print("[alert] Something went wrong — check your .env values.")

    print("\n--- To test prediction error alert, run: py alert.py error ---")