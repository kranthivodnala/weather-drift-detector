# 🌤️ Weather Drift Detector

An MLOps monitoring system that fetches live weather data, makes temperature predictions, and sends **WhatsApp alerts** when the model starts drifting or making large errors — automatically, every hour.

> Built as part of a 20-hour MLOps learning plan by a DevOps engineer transitioning into MLOps.

---

## What This Does

AI models go stale silently — nobody notices until it's too late. This system acts like a **smoke detector for your ML model**. Every hour it:

1. Fetches real weather data from Open-Meteo API
2. Runs predictions using a trained Linear Regression model
3. Compares predictions against actuals to detect drift
4. Sends a WhatsApp alert if something goes wrong

Two types of alerts are supported:

- **Distribution Drift** — model predictions are statistically shifting away from the training distribution (caught via KS test)
- **High Prediction Error** — model is making large errors on recent data (caught via MAE threshold)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Weather Data | Open-Meteo API (free, no key needed) |
| ML Model | Linear Regression (scikit-learn) |
| Experiment Tracking | MLflow |
| Drift Detection | Evidently AI + SciPy KS Test |
| Alerts | Twilio WhatsApp API |
| API + Metrics | FastAPI + Prometheus |
| Dashboard | Streamlit + Plotly |
| Orchestration | APScheduler |

---

## Project Structure

```
weather-drift-detector/
├── app/
│   ├── fetch_weather.py      # Open-Meteo API fetcher
│   ├── train_model.py        # scikit-learn training + MLflow logging
│   ├── predict.py            # run predictions on live data
│   ├── drift_detector.py     # Evidently + SciPy KS drift detection
│   ├── alert.py              # Twilio WhatsApp alerts
│   ├── api.py                # FastAPI + Prometheus metrics endpoint
│   └── scheduler.py          # APScheduler pipeline orchestration
├── dashboard/
│   └── streamlit_app.py      # Live drift dashboard
├── data/                     # Auto-created at runtime (gitignored)
│   ├── weather_log.csv
│   ├── predictions_log.csv
│   ├── drift_log.csv
│   ├── reference_data.csv
│   ├── model.pkl
│   └── drift_report.html
├── mlruns/                   # MLflow experiment store (gitignored)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

### 1. Clone and create virtual environment

```bash
git clone https://github.com/YOUR_USERNAME/weather-drift-detector.git
cd weather-drift-detector
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your values:

```
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=your_auth_token_here
YOUR_PHONE=+11234567890
```

**Getting Twilio credentials:**
- Sign up free at [console.twilio.com](https://console.twilio.com)
- Account SID and Auth Token are on the dashboard home page
- `YOUR_PHONE` is your personal WhatsApp number (with country code)

**WhatsApp sandbox setup (one-time):**
- Go to Console → Messaging → Try it out → Send a WhatsApp message
- WhatsApp the join code to `+1 415 523 8886` from your phone (e.g. `join sandy-elephant`)
- You'll get a confirmation reply — now you can receive alerts

### 3. Start MLflow server (optional but recommended)

```bash
mlflow server --host 0.0.0.0 --port 5000
```

### 4. Train the model

```bash
cd app
py train_model.py
```

Creates `data/model.pkl` and `data/reference_data.csv` — the baseline for drift detection.

### 5. Test WhatsApp alert

```bash
py alert.py          # test distribution drift alert
py alert.py error    # test high prediction error alert
```

You should receive a WhatsApp message within seconds.

### 6. Run the full pipeline

```bash
# Terminal 1 — pipeline (runs every 60 minutes)
py scheduler.py

# Terminal 2 — dashboard
streamlit run ../dashboard/streamlit_app.py
```

---

## Running Services

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI | http://localhost:8000 |
| MLflow UI | http://localhost:5000 |
| Prometheus Metrics | http://localhost:8000/metrics |
| Evidently Drift Report | http://localhost:8000/drift/report |

---

## How Drift Detection Works

**Distribution Drift (KS Test)**
Uses the Kolmogorov-Smirnov test to compare the statistical distribution of current predictions against the reference baseline. If the p-value drops below 0.05, the distributions are significantly different — drift is detected.

**High Prediction Error (MAE)**
Calculates the Mean Absolute Error of predictions over the last 24 hours. If the average error exceeds 5°C, an alert fires immediately.

Both thresholds are configurable at the top of `alert.py`:

```python
PREDICTION_ERROR_THRESHOLD_C = 5.0
DRIFT_P_VALUE_THRESHOLD = 0.05
```

---

## DevOps → MLOps Mapping

This project was built to leverage existing DevOps skills:

| DevOps Concept | MLOps Equivalent Used Here |
|---|---|
| CloudWatch alarms | Evidently drift detection + WhatsApp alerts |
| Grafana dashboards | Streamlit drift dashboard |
| Jenkins pipelines | APScheduler hourly pipeline |
| Artifactory | MLflow Model Registry |
| Health check endpoints | FastAPI `/health` + `/metrics` |

---

## What's Next

- [ ] Deploy to AWS ECS with Terraform (Hour 10 of MLOps plan)
- [ ] Add Grafana dashboard with Prometheus metrics
- [ ] Auto-retrain when drift is detected (Project 7 — Auto-Retraining Bot)
- [ ] Add Docker + docker-compose for production deployment

---

## Part of the MLOps Mastery Plan

This is Project 2 of a 20-hour MLOps learning plan built for a DevOps engineer with 7+ years.