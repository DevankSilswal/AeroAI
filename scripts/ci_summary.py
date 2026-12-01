"""Publish a consolidated Markdown summary for the staged CI pipeline."""

import json
from pathlib import Path

mon = Path("data/monitoring")


def load(name):
    p = mon / name
    return json.loads(p.read_text()) if p.exists() else {}


q = load("quality_report.json")
t = load("training_report.json")
d = load("drift_report.json")
promotion = load("promotion_result.json")
forecast_path = Path("forecast.json")
forecast = json.loads(forecast_path.read_text()) if forecast_path.exists() else {}

print("### AeroAI pipeline run")
print()
print("| Stage | Result |")
print("|---|---|")

if q:
    peak = q.get("solar_peak_hour")
    peak = f"{peak}:00" if peak is not None else "n/a"
    start = str(q.get("start", "?"))[:10]
    end = str(q.get("end", "?"))[:10]
    print(
        f"| CPCB ingest + validation | {q.get('rows', '?')} hourly rows, "
        f"{start} → {end}, age {q.get('data_age_days', '?')} d, solar peak {peak} |"
    )

if t:
    gate = t["gate"]
    verdict = "PASS" if gate.get("promote") else "REJECTED"
    ci = gate.get("skill_ci90", "n/a")
    print(
        f"| Walk-forward comparison | {t.get('n_folds', '?')} folds, "
        f"{t.get('n_rows', '?')} labelled days |"
    )
    print(
        f"| Statistical gate | {verdict}: skill {gate.get('skill', 0):+.1%}, "
        f"90% CI {ci}, folds won {gate.get('folds_won_pct', 0):.0%} |"
    )

if promotion:
    state = "NEW CANDIDATE PROMOTED" if promotion.get("promoted") else "EXISTING CHAMPION RETAINED"
    print(f"| Champion decision | **{state}** — {promotion.get('reason', 'n/a')} |")
    integrity = "SHA256 verified" if promotion.get("champion_available") else "INVALID / MISSING"
    print(f"| Champion integrity | {integrity} |")

if d:
    print(
        f"| Feature drift | {d.get('share_flagged')} of {d.get('features_scored')} "
        f"{'DRIFT' if d.get('drift_detected') else 'within threshold'} |"
    )

if forecast:
    print(
        f"| Forecast API | AQI {forecast.get('predicted_aqi', 'n/a')} for "
        f"{forecast.get('forecast_for', 'n/a')} ({forecast.get('category', 'n/a')}, "
        f"model `{forecast.get('model_version', 'n/a')}`) |"
    )

if t:
    print()
    print("| Model | MAE | RMSE | R² | Skill vs persistence |")
    print("|---|---:|---:|---:|---:|")
    for name, result in t.get("results", {}).items():
        print(
            f"| {name} | {result['mae']:.2f} | {result['rmse']:.2f} | "
            f"{result.get('r2', 0):.3f} | {result['skill_vs_persistence']:+.1%} |"
        )
