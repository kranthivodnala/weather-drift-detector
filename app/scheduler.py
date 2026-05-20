import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from fetch_weather import fetch_weather, save_to_log
from predict import predict
from drift_detector import check_drift, load_reference
from alert import send_whatsapp_alert, check_prediction_error

scheduler = BlockingScheduler(timezone="UTC")

# How often to run the pipeline (change to hours=1 in production)
RUN_EVERY_MINUTES = 5


def run_pipeline():
    """
    Full pipeline:
    1. Fetch live weather data
    2. Run predictions and log them
    3. Check for drift vs reference baseline
    4. Fire WhatsApp alert if drift detected
    """
    print(f"\n{'='*50}")
    print(f"[scheduler] Pipeline run started at {datetime.utcnow().isoformat()} UTC")
    print(f"{'='*50}")

    try:
        # Step 1: Fetch
        df = fetch_weather()
        save_to_log(df)

        # Step 2: Predict
        predictions = predict(df)

        # Step 3: Drift check
        reference = load_reference()
        drift_result = check_drift(reference=reference, current=predictions)

        print(f"\n[scheduler] Drift result:")
        print(f"  is_drifting:  {drift_result['is_drifting']}")
        print(f"  KS stat:      {drift_result['primary_ks_stat']}")
        print(f"  p-value:      {drift_result['primary_p_value']}")

        # Step 4: Alert if distribution drift detected
        if drift_result["is_drifting"]:
            print(f"[scheduler] DRIFT DETECTED — sending WhatsApp alert...")
            send_whatsapp_alert(drift_result, alert_type="Distribution Drift")
        else:
            print(f"[scheduler] No distribution drift detected.")

        # Step 5: Alert if prediction error is too high
        print(f"[scheduler] Checking prediction error...")
        check_prediction_error(predictions)

    except FileNotFoundError as e:
        print(f"[scheduler] ERROR: {e}")
        print("[scheduler] Hint: Run train_model.py first to create reference data.")
    except Exception as e:
        print(f"[scheduler] Unexpected error: {e}")
        import traceback
        traceback.print_exc()

    print(f"[scheduler] Pipeline run complete.\n")


@scheduler.scheduled_job(
    "interval",
    minutes=RUN_EVERY_MINUTES,
    id="weather_pipeline",
    name="Weather Drift Pipeline",
)
def scheduled_run():
    run_pipeline()


if __name__ == "__main__":
    print(f"[scheduler] Starting — will run every {RUN_EVERY_MINUTES} minutes.")
    print("[scheduler] Running pipeline once immediately on startup...")

    # Run immediately on start, then on schedule
    run_pipeline()

    print(f"[scheduler] Scheduler active. Next run in {RUN_EVERY_MINUTES} minutes. Ctrl+C to stop.\n")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("\n[scheduler] Stopped.")