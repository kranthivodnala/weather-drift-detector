import requests
import pandas as pd
from datetime import datetime
import os

# Default: Orlando, FL (change to your city)
DEFAULT_LAT = 28.5383
DEFAULT_LON = -81.3792
CITY_NAME = "Orlando"

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def fetch_weather(lat=DEFAULT_LAT, lon=DEFAULT_LON):
    """Fetch hourly weather data from Open-Meteo API (free, no key needed)."""
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=temperature_2m,relativehumidity_2m,windspeed_10m,apparent_temperature"
        "&temperature_unit=celsius"
        "&windspeed_unit=kmh"
        "&forecast_days=2"
    )

    print(f"[fetch] Fetching weather for {CITY_NAME} ({lat}, {lon})...")
    response = requests.get(url, timeout=10)
    response.raise_for_status()

    data = response.json()["hourly"]
    df = pd.DataFrame({
        "time": data["time"],
        "temperature_2m": data["temperature_2m"],
        "humidity": data["relativehumidity_2m"],
        "windspeed": data["windspeed_10m"],
        "apparent_temp": data["apparent_temperature"],
    })
    df["fetched_at"] = datetime.utcnow().isoformat()
    df["city"] = CITY_NAME

    print(f"[fetch] Got {len(df)} rows. Latest temp: {df['temperature_2m'].iloc[-1]}°C")
    return df


def save_to_log(df: pd.DataFrame):
    """Append fetched data to the rolling weather log CSV."""
    os.makedirs(DATA_DIR, exist_ok=True)
    log_path = os.path.join(DATA_DIR, "weather_log.csv")

    if os.path.exists(log_path):
        df.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df.to_csv(log_path, index=False)

    print(f"[fetch] Saved to {log_path}")


if __name__ == "__main__":
    df = fetch_weather()
    save_to_log(df)
    print(df.tail(5).to_string())
