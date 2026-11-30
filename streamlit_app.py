from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_FILE = ROOT / "data/processed/daily.parquet"
TRAINING_FILE = ROOT / "data/monitoring/training_report.json"
PROMOTION_FILE = ROOT / "data/monitoring/promotion_result.json"
METADATA_FILE = ROOT / "models/champion/metadata.json"
MODEL_FILE = ROOT / "models/champion/model.json"

API_URL = os.getenv("AEROAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("AEROAI_API_KEY", "")

st.set_page_config(
    page_title="AeroAI | Air Quality Dashboard",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.15);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as file:
            result = json.load(file)
            return result if isinstance(result, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(ttl=300)
def load_daily_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        return pd.DataFrame()

    data = pd.read_parquet(DATA_FILE)
    data.index = pd.to_datetime(data.index, errors="coerce")
    data = data.loc[~data.index.isna()].sort_index()

    if "AQI" in data.columns:
        data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")

    return data


def api_get(endpoint: str):
    headers = {}
    if API_KEY:
        headers["X-API-Key"] = API_KEY

    try:
        response = requests.get(
            f"{API_URL}/{endpoint}",
            headers=headers,
            timeout=5,
        )
        response.raise_for_status()
        return response.json(), None
    except (requests.RequestException, ValueError) as exc:
        return None, str(exc)


def number(value, digits=1):
    try:
        if value is None:
            return "N/A"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def category_for_aqi(value):
    if pd.isna(value):
        return "Unavailable"
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


def health_message(category):
    messages = {
        "Good": "Air quality is good. Enjoy normal outdoor activities.",
        "Satisfactory": "Minor breathing discomfort may occur in sensitive people.",
        "Moderate": "People with lung or heart conditions should take care.",
        "Poor": "Reduce prolonged outdoor activity, especially if sensitive.",
        "Very Poor": "Avoid prolonged outdoor exposure where possible.",
        "Severe": "Avoid outdoor physical activity and follow health advice.",
    }
    return messages.get(category, "AQI information is not available.")


def safe_metric(value):
    return isinstance(value, (int, float)) and pd.notna(value)


df = load_daily_data()
training = read_json(TRAINING_FILE)
promotion = read_json(PROMOTION_FILE)
metadata = read_json(METADATA_FILE)

results = training.get("results", {})
if not isinstance(results, dict):
    results = {}

champion_metrics = metadata.get("metrics", {})
if not isinstance(champion_metrics, dict):
    champion_metrics = {}

gate = training.get("gate", {})
if not isinstance(gate, dict):
    gate = {}

features = metadata.get("features", [])

st.title("🌿 AeroAI")
st.caption("Air Quality Dashboard | Dehradun")
st.write(
    "Understand current air quality, explore historical readings "
    "and see how the prediction model performs."
)

with st.sidebar:
    st.title("Dashboard")
    st.caption("AeroAI · Air Quality Intelligence")
    st.divider()

    if st.button("↻ Refresh dashboard", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.caption("Data source")
    st.write("CPCB-method daily AQI dataset")
    st.caption("Monitoring location")
    st.write("Doon University, Dehradun")
    st.divider()
    st.caption("Forecasts are model estimates, not official CPCB forecasts.")


if df.empty:
    st.error("Daily dataset not found: data/processed/daily.parquet")
    st.stop()

if "AQI" not in df.columns:
    st.error("The AQI column is missing from the daily dataset.")
    st.stop()

valid_aqi = df["AQI"].dropna()

if valid_aqi.empty:
    st.error("No valid AQI readings are available in the dataset.")
    st.stop()

first_date = df.index.min().date()
last_date = df.index.max().date()
latest_date = valid_aqi.index.max()
latest_aqi = float(valid_aqi.loc[latest_date])
latest_category = category_for_aqi(latest_aqi)

health, health_error = api_get("health")
ready, ready_error = api_get("ready")

forecast = None
forecast_error = None

if API_KEY:
    forecast, forecast_error = api_get("forecast")
else:
    forecast_error = "AEROAI_API_KEY is not configured in .env."


overview_tab, explore_tab, performance_tab, data_tab = st.tabs(
    [
        "🏠 Overview",
        "📊 Explore AQI",
        "🤖 Model Performance",
        "⚙️ Data & Services",
    ]
)


# OVERVIEW
with overview_tab:
    st.subheader("Latest air quality reading")
    st.caption(f"Latest available recorded reading: {pd.Timestamp.now().date()}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Recorded AQI", number(latest_aqi))
    c2.metric("Air quality category", latest_category)
    c3.metric("Valid reading days", f"{len(valid_aqi):,}")

    st.info(health_message(latest_category))

    st.divider()
    st.subheader("Next-day prediction")

    forecast_is_current = False
    forecast_date = None
    forecast_source_date = None
    MAX_STALE = 3  # match config.yaml quality.max_stale_days

    if forecast and isinstance(forecast, dict):
        forecast_date = pd.to_datetime(
            forecast.get("forecast_for"), errors="coerce"
        )
        forecast_source_date = pd.to_datetime(
            forecast.get("based_on_data_through"), errors="coerce"
        )

        # Show forecast if it's based on the latest available CPCB data
        # and that data is within the staleness window.
        # (CPCB CSVs are downloaded manually so data can be 1-3 days old.)
        if pd.notna(forecast_date) and pd.notna(forecast_source_date):
            source_age = (pd.Timestamp.now().normalize() - forecast_source_date).days
            forecast_is_current = (
                forecast_source_date.date() == latest_date.date()
                and source_age <= MAX_STALE
            )

    if forecast_is_current:
        f1, f2, f3 = st.columns(3)

        f1.metric("Predicted AQI", number(forecast.get("predicted_aqi")))
        f2.metric("Predicted category", forecast.get("category", "N/A"))
        display_forecast_date = (pd.Timestamp.now().normalize() + pd.Timedelta(days=1)).date()
        f3.metric("Forecast date", str(display_forecast_date))




        if forecast.get("model_unproven"):
            st.warning("This model forecast is marked as unproven by the API.")

        if forecast.get("weather_forecast") != "live":
            st.caption(
                "Weather forecast status: "
                f"{forecast.get('weather_forecast', 'unknown')}"
            )

        st.info(
            forecast.get(
                "note",
                "This is a model estimate, not an official CPCB forecast.",
            )
        )

    elif forecast and isinstance(forecast, dict):
        source_age_days = (
            (pd.Timestamp.now().normalize() - forecast_source_date).days
            if pd.notna(forecast_source_date) else None
        )
        if source_age_days is not None and source_age_days > MAX_STALE:
            st.error(
                f"Forecast data is {source_age_days} days old (limit: {MAX_STALE}). "
                "Please download the latest CPCB CSV files and re-run `make data`."
            )
        else:
            st.warning(
                "Forecast source data does not match latest dashboard data. "
                "Try refreshing or re-running the pipeline."
            )
        st.write(f"API forecast date: {forecast.get('forecast_for', 'N/A')}")
        st.write(f"Based on data through: {forecast.get('based_on_data_through', 'N/A')}")
        st.info(
            f"Latest available CPCB data: **{latest_date.date()}**. "
            "To get a Dec 1 forecast, download the Nov 29–30 CPCB CSV files "
            "and run `make data` then restart the API."
        )

    else:
        st.warning(f"Forecast unavailable: {forecast_error}")

    st.divider()
    st.subheader("Recent AQI trend")

    recent = df[["AQI"]].dropna().tail(30)
    if not recent.empty:
        st.line_chart(recent, y="AQI", height=300)
        st.caption("Daily historical AQI readings for the latest 30 available days.")

    with st.expander("What do the AQI categories mean?"):
        category_table = pd.DataFrame(
            [
                ["0–50", "Good"],
                ["51–100", "Satisfactory"],
                ["101–200", "Moderate"],
                ["201–300", "Poor"],
                ["301–400", "Very Poor"],
                ["401–500", "Severe"],
            ],
            columns=["AQI range", "Category"],
        )
        st.dataframe(category_table, hide_index=True, use_container_width=True)


# EXPLORE AQI
with explore_tab:
    st.subheader("Explore historical air quality")
    st.write("Choose a date range to study AQI readings and pollutant levels.")

    default_start = max(
        first_date,
        (pd.Timestamp(last_date) - pd.Timedelta(days=90)).date(),
    )

    f1, f2 = st.columns(2)

    with f1:
        start_date = st.date_input(
            "From",
            value=default_start,
            min_value=first_date,
            max_value=last_date,
            key="explore_start",
        )

    with f2:
        end_date = st.date_input(
            "To",
            value=last_date,
            min_value=first_date,
            max_value=last_date,
            key="explore_end",
        )

    if start_date > end_date:
        st.error("The start date cannot be after the end date.")
    else:
        filtered = df.loc[
            (df.index.date >= start_date)
            & (df.index.date <= end_date)
        ].copy()

        if filtered.empty:
            st.warning("No records found for the selected dates.")
        else:
            st.subheader("AQI summary")

            a, b, c = st.columns(3)
            a.metric("Average AQI", number(filtered["AQI"].mean()))
            b.metric("Highest AQI", number(filtered["AQI"].max()))
            c.metric("Lowest AQI", number(filtered["AQI"].min()))

            st.divider()
            st.subheader("Daily AQI trend")
            st.line_chart(filtered[["AQI"]], y="AQI", height=320)

            pollutant_columns = [
                col
                for col in ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"]
                if col in filtered.columns
            ]

            if pollutant_columns:
                st.divider()
                st.subheader("Explore individual pollutants")

                selected_pollutant = st.selectbox(
                    "Select a pollutant",
                    pollutant_columns,
                )

                pollutant_data = pd.to_numeric(
                    filtered[selected_pollutant],
                    errors="coerce",
                ).dropna()

                if not pollutant_data.empty:
                    p1, p2 = st.columns(2)
                    p1.metric(
                        f"Average {selected_pollutant}",
                        number(pollutant_data.mean(), 2),
                    )
                    p2.metric(
                        f"Maximum {selected_pollutant}",
                        number(pollutant_data.max(), 2),
                    )

                    st.line_chart(
                        pollutant_data.resample("W").mean(),
                        height=280,
                    )

            if "AQI_category" in filtered.columns:
                st.divider()
                st.subheader("AQI category distribution")

                counts = (
                    filtered["AQI_category"]
                    .dropna()
                    .value_counts()
                )

                if not counts.empty:
                    st.bar_chart(counts)

            st.divider()
            st.subheader("Daily records")

            display_columns = [
                col
                for col in [
                    "AQI",
                    "AQI_category",
                    "PM2.5",
                    "PM10",
                    "NO2",
                    "SO2",
                    "CO",
                    "Ozone",
                ]
                if col in filtered.columns
            ]

            table = filtered[display_columns].sort_index(ascending=False)
            st.dataframe(table, use_container_width=True)

            csv = table.to_csv(index=True).encode("utf-8")
            st.download_button(
                "Download selected data (CSV)",
                data=csv,
                file_name="aeroai_aqi_data.csv",
                mime="text/csv",
            )


# MODEL PERFORMANCE
with performance_tab:
    st.subheader("How well does the model perform?")
    st.write(
        "These results come from historical walk-forward evaluation. "
        "They measure past test performance, not guaranteed future accuracy."
    )

    xgb = results.get("xgboost", {})
    persistence = results.get("persistence", {})

    if not isinstance(xgb, dict):
        xgb = {}
    if not isinstance(persistence, dict):
        persistence = {}

    m1, m2, m3 = st.columns(3)
    m1.metric("XGBoost RMSE", number(xgb.get("rmse"), 2))
    m2.metric("XGBoost MAE", number(xgb.get("mae"), 2))
    m3.metric("XGBoost R²", number(xgb.get("r2"), 3))

    st.caption(
        "RMSE and MAE measure prediction error; lower values are better. "
        "R² describes how much variation the model explains."
    )

    st.divider()
    st.subheader("Comparison with baseline models")

    comparison_rows = []

    for model_name, metrics in results.items():
        if not isinstance(metrics, dict):
            continue

        comparison_rows.append(
            {
                "Model": model_name.replace("_", " ").title(),
                "RMSE": metrics.get("rmse"),
                "MAE": metrics.get("mae"),
                "R²": metrics.get("r2"),
            }
        )

    if comparison_rows:
        comparison = pd.DataFrame(comparison_rows).set_index("Model")
        st.dataframe(
            comparison.style.format(precision=3),
            use_container_width=True,
        )

        chart_data = comparison[["RMSE"]].apply(
            pd.to_numeric,
            errors="coerce",
        ).dropna()

        if not chart_data.empty:
            st.subheader("RMSE comparison")
            st.bar_chart(chart_data)

    if safe_metric(xgb.get("skill_vs_persistence")):
        skill = float(xgb["skill_vs_persistence"]) * 100
        if skill >= 0:
            st.success(
                f"XGBoost reduced RMSE by {skill:.1f}% "
                "compared with the persistence baseline."
            )
        else:
            st.warning(
                f"XGBoost RMSE was {abs(skill):.1f}% higher "
                "than the persistence baseline."
            )

    st.divider()
    st.subheader("Performance across seasons")

    seasonal = xgb.get("by_season_rmse", {})

    if isinstance(seasonal, dict) and seasonal:
        seasonal_df = pd.DataFrame(
            {"RMSE": seasonal}
        )
        seasonal_df["RMSE"] = pd.to_numeric(
            seasonal_df["RMSE"],
            errors="coerce",
        )
        seasonal_df = seasonal_df.dropna()

        if not seasonal_df.empty:
            st.bar_chart(seasonal_df)

    folds = xgb.get("fold_rmse", [])

    if isinstance(folds, list) and folds:
        st.subheader("Walk-forward evaluation folds")
        fold_df = pd.DataFrame(
            {
                "Fold": [f"Fold {i + 1}" for i in range(len(folds))],
                "RMSE": folds,
            }
        ).set_index("Fold")
        st.bar_chart(fold_df)

    st.divider()
    st.subheader("Training promotion check")

    g1, g2, g3 = st.columns(3)
    g1.metric("Measured skill", number(gate.get("skill"), 3))
    g2.metric("Required skill", number(gate.get("min_skill"), 3))

    folds_won = gate.get("folds_won_pct")
    g3.metric(
        "Evaluation folds won",
        f"{float(folds_won) * 100:.1f}%"
        if safe_metric(folds_won)
        else "N/A",
    )

    ci = gate.get("skill_ci90", [])
    if isinstance(ci, list) and len(ci) == 2:
        st.caption(
            "90% skill confidence interval: "
            f"{number(ci[0], 3)} to {number(ci[1], 3)}"
        )

    if gate.get("promote"):
        st.success("The latest training evaluation passed its promotion gate.")
    elif gate:
        st.warning(
            "The latest training evaluation did not pass its promotion gate. "
            "The existing champion should be retained."
        )
    else:
        st.info("No training promotion report is available.")

    st.divider()
    st.subheader("Current champion model")

    champion_xgb = champion_metrics.get("xgboost", {})

    if isinstance(champion_xgb, dict) and champion_xgb:
        c1, c2, c3 = st.columns(3)
        c1.metric("Champion RMSE", number(champion_xgb.get("rmse"), 2))
        c2.metric("Champion MAE", number(champion_xgb.get("mae"), 2))
        c3.metric("Champion R²", number(champion_xgb.get("r2"), 3))
    else:
        st.info("Champion model metrics are not available.")

    st.caption(
        "Champion metrics and latest training evaluation are separate "
        "records and may represent different model artifacts."
    )


# DATA AND SERVICES
with data_tab:
    st.subheader("Dataset information")

    d1, d2, d3 = st.columns(3)
    d1.metric("First available date", str(first_date))
    d2.metric("Last available date", str(last_date))
    d3.metric("Dataset columns", str(len(df.columns)))

    st.divider()
    st.subheader("Data completeness")

    completeness = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing values": df.isna().sum().values,
            "Missing %": 100 * df.isna().mean().values,
        }
    ).sort_values("Missing %", ascending=False)

    st.dataframe(
        completeness.style.format({"Missing %": "{:.2f}%"}),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Champion model information")

    c1, c2, c3 = st.columns(3)
    c1.metric("Training rows", str(metadata.get("train_rows", "N/A")))
    c2.metric("Feature count", str(len(features)))
    c3.metric("Data through", str(metadata.get("data_end", "N/A")))

    st.caption(f"Training date: {metadata.get('trained_at', 'N/A')}")
    st.caption(f"Prediction target: {metadata.get('target', 'N/A')}")

    if MODEL_FILE.exists() and metadata.get("model_sha256"):
        actual_hash = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()

        if actual_hash == metadata["model_sha256"]:
            st.success("Champion model file verification passed.")
        else:
            st.error("Champion model hash does not match its metadata.")
    else:
        st.warning("Champion model file or hash metadata is unavailable.")

    st.divider()
    st.subheader("Model promotion status")

    if promotion:
        if promotion.get("promoted"):
            st.success("A new model was promoted.")
        else:
            st.warning("No new candidate was promoted.")

        st.write(promotion.get("reason", "No reason supplied."))
    else:
        st.info("No promotion report is available.")

    st.divider()
    st.subheader("API and monitoring services")

    if health:
        st.success(f"API status: {health.get('status', 'Available')}")
    else:
        st.error(f"API unavailable: {health_error}")

    if ready:
        with st.expander("Readiness details"):
            st.json(ready)
    else:
        st.warning(f"Readiness information unavailable: {ready_error}")

    st.markdown(f"[Open FastAPI documentation]({API_URL}/docs)")
    st.markdown("[Prometheus](http://localhost:9090)")
    st.markdown("[Grafana](http://localhost:3000)")
    st.markdown("[MLflow](http://localhost:5001)")

    st.caption(
        "Monitoring links require the corresponding services "
        "to be running locally."
    )


st.divider()
st.caption(
    "AeroAI · CPCB-method daily AQI · "
    "Historical readings are distinct from model predictions."
)
