"""Print a markdown summary of the last pipeline run (used for the GitHub job summary)."""
import json
from pathlib import Path

mon = Path("data/monitoring")


def load(name):
    p = mon / name
    return json.loads(p.read_text()) if p.exists() else {}


q, t, d = load("quality_report.json"), load("training_report.json"), load("drift_report.json")
peak = q.get("solar_peak_hour")
peak = f"{peak}:00" if peak is not None else "n/a"
print("### AeroAI pipeline run")
print()
print("| Stage | Result |")
print("|---|---|")
print(f"| Ingest + validate | {q.get('rows', '?')} hourly rows, {q.get('start', '?')[:10]} -> "
      f"{q.get('end', '?')[:10]}, data age {q.get('data_age_days', '?')} d, "
      f"solar peak {peak} |")
if t:
    g = t["gate"]
    print(f"| Train (walk-forward) | {t['n_folds']} folds, {t['n_rows']} labelled days |")
    verdict = "PASS" if g["promote"] else "NOT PROMOTED"
    print(f"| Gate | skill {g['skill']:+.1%}, 90% CI {g.get('skill_ci90')}, "
          f"folds won {g['folds_won_pct']:.0%} -> **{verdict}** |")
if d:
    print(f"| Drift | {d.get('share_flagged')} of {d.get('features_scored')} features flagged -> "
          f"{'DRIFT' if d.get('drift_detected') else 'ok'} |")
if t:
    print()
    print("| Model | RMSE | MAE | skill vs persistence |")
    print("|---|---|---|---|")
    for name, r in t["results"].items():
        print(f"| {name} | {r['rmse']:.2f} | {r['mae']:.2f} | {r['skill_vs_persistence']:+.1%} |")
