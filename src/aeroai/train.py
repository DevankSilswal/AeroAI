"""Walk-forward training and evaluation with baselines and a promotion gate.

Models compared on identical expanding-window folds:
  persistence  : AQI(t+1) = AQI(t)                (the bar to beat)
  climatology  : mean AQI of the target month in the training window
  ridge        : linear benchmark
  xgboost      : the only promotable model (saved as native JSON, never pickle)
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SEASONS = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "pre-monsoon",
    4: "pre-monsoon",
    5: "pre-monsoon",
    6: "monsoon",
    7: "monsoon",
    8: "monsoon",
    9: "monsoon",
    10: "post-monsoon",
    11: "post-monsoon",
}


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def make_folds(dates: pd.DatetimeIndex, n_splits: int, test_days: int, min_train_days: int):
    """Expanding-window folds. Test blocks are the last n_splits*test_days calendar days."""
    last = dates.max()
    folds = []
    for k in range(n_splits):
        test_end = last - pd.Timedelta(days=(n_splits - 1 - k) * test_days)
        test_start = test_end - pd.Timedelta(days=test_days - 1)
        train_mask = dates < test_start
        test_mask = (dates >= test_start) & (dates <= test_end)
        if train_mask.sum() >= min_train_days and test_mask.sum() > 0:
            folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))
    if not folds:
        raise ValueError("Not enough history for walk-forward folds; need more data.")
    return folds


def skill_ci(
    y, p_model, p_base, block: int = 7, n_boot: int = 2000, seed: int = 42, alpha: float = 0.10
) -> tuple[float, float]:
    """Moving-block bootstrap CI of skill = 1 - RMSE(model)/RMSE(baseline) over test days.

    Daily errors are autocorrelated, so whole `block`-day chunks are resampled together.
    Returns the (alpha/2, 1 - alpha/2) percentiles.
    """
    y, pm, pb = (np.asarray(v, dtype=float) for v in (y, p_model, p_base))
    e_m, e_b = (y - pm) ** 2, (y - pb) ** 2
    n = len(y)
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, max(n - block + 1, 1), size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    skills = 1 - np.sqrt(e_m[idx].mean(axis=1)) / np.sqrt(e_b[idx].mean(axis=1))
    lo, hi = np.quantile(skills, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _xgb(cfg: dict) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2.0,
        tree_method="hist",
        device=cfg["training"].get("device", "cpu"),
        random_state=cfg["training"]["seed"],
        n_jobs=-1,
    )


def _ridge() -> object:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))


def _fit_predict(name: str, Xtr, ytr, Xte, cfg: dict) -> np.ndarray:
    if name == "persistence":
        return Xte["AQI"].to_numpy()
    if name == "climatology":
        month_tr = (Xtr.index + pd.Timedelta(days=1)).month
        means = ytr.groupby(month_tr).mean()
        month_te = (Xte.index + pd.Timedelta(days=1)).month
        return pd.Series(month_te).map(means).fillna(ytr.mean()).to_numpy()
    model = _xgb(cfg) if name == "xgboost" else _ridge()
    model.fit(Xtr, ytr)
    return model.predict(Xte)


def _subindex_predict(Xtr, Xte, sub_tr: pd.DataFrame, cfg: dict) -> np.ndarray:
    """One XGBoost per pollutant sub-index (next day); AQI = max of the predicted sub-indices."""
    preds = []
    for col in sub_tr.columns:
        ok = sub_tr[col].notna().to_numpy()
        if ok.sum() < 100:
            continue
        m = _xgb(cfg)
        m.fit(Xtr[ok], sub_tr[col][ok])
        preds.append(m.predict(Xte))
    return np.max(preds, axis=0)


def evaluate(
    X: pd.DataFrame, y: pd.Series, cfg: dict, sub_targets: pd.DataFrame | None = None
) -> dict:
    """Walk-forward comparison. `sub_targets` (next-day sub-indices, aligned to X) adds the
    experimental 'xgb_subindex' model; the promotion gate still judges plain 'xgboost'."""
    t = cfg["training"]
    lab = y.notna() & X["AQI"].notna()
    X, y = X[lab], y[lab]
    if sub_targets is not None:
        sub_targets = sub_targets[lab]
    folds = make_folds(X.index, t["n_splits"], t["test_days"], t["min_train_days"])

    names = ["persistence", "climatology", "ridge", "xgboost"]
    if sub_targets is not None:
        names.append("xgb_subindex")
    oof = {n: [] for n in names}
    fold_rmse = {n: [] for n in names}
    idx_all, y_all = [], []

    for tr, te in folds:
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        idx_all.append(Xte.index)
        y_all.append(yte.to_numpy())
        for n in names:
            if n == "xgb_subindex":
                p = _subindex_predict(Xtr, Xte, sub_targets.iloc[tr], cfg)
            else:
                p = _fit_predict(n, Xtr, ytr, Xte, cfg)
            oof[n].append(p)
            fold_rmse[n].append(rmse(yte, p))

    y_cat = np.concatenate(y_all)
    idx_cat = idx_all[0].append(idx_all[1:]) if len(idx_all) > 1 else idx_all[0]
    seasons = pd.Series((idx_cat + pd.Timedelta(days=1)).month).map(SEASONS).to_numpy()

    results = {}
    for n in names:
        p = np.concatenate(oof[n])
        ok = ~np.isnan(p)
        results[n] = {
            "rmse": rmse(y_cat[ok], p[ok]),
            "mae": float(mean_absolute_error(y_cat[ok], p[ok])),
            "r2": float(r2_score(y_cat[ok], p[ok])),
            "fold_rmse": [round(v, 3) for v in fold_rmse[n]],
            "by_season_rmse": {
                s: rmse(y_cat[ok & (seasons == s)], p[ok & (seasons == s)])
                for s in sorted(set(seasons))
                if (ok & (seasons == s)).sum() > 5
            },
        }
    base = results["persistence"]["rmse"]
    for n in names:
        results[n]["skill_vs_persistence"] = 1 - results[n]["rmse"] / base

    wins = np.mean(np.array(fold_rmse["xgboost"]) < np.array(fold_rmse["persistence"]))
    gate = {
        "skill": results["xgboost"]["skill_vs_persistence"],
        "min_skill": t["min_skill"],
        "folds_won_pct": float(wins),
        "min_folds_won_pct": t["min_folds_won_pct"],
    }
    ci_lo, ci_hi = skill_ci(
        y_cat, np.concatenate(oof["xgboost"]), np.concatenate(oof["persistence"]), seed=t["seed"]
    )
    gate["skill_ci90"] = [round(ci_lo, 4), round(ci_hi, 4)]
    gate["promote"] = bool(
        gate["skill"] >= t["min_skill"]
        and wins >= t["min_folds_won_pct"]
        and ci_lo > 0  # the improvement must be distinguishable from noise
    )
    return {"n_folds": len(folds), "n_rows": int(len(X)), "results": results, "gate": gate}


def fit_and_save_champion(
    X: pd.DataFrame, y: pd.Series, cfg: dict, report: dict, model_dir: Path, data_end: str
) -> Path:
    lab = y.notna() & X["AQI"].notna()
    model = _xgb(cfg)
    model.fit(X[lab], y[lab])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.json"  # native XGBoost format: no pickle, no code execution
    model.save_model(model_path)
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": list(X.columns),
        "target": "AQI next day (CPCB method, daily)",
        "data_end": data_end,
        "train_rows": int(lab.sum()),
        "metrics": {k: report["results"][k] for k in ("xgboost", "persistence")},
        "gate": report["gate"],
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    return model_path


def log_mlflow(cfg: dict, report: dict) -> None:
    """Log walk-forward metrics, promotion decision, and report to MLflow."""
    import mlflow

    settings = cfg.get("mlflow", {})
    tracking_uri = settings.get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(settings["experiment"])

    gate = report["gate"]
    with mlflow.start_run(run_name="walk-forward"):
        mlflow.set_tags(
            {
                "project": "AeroAI",
                "run_type": "walk_forward_training",
                "promotion_status": str(gate["promote"]),
                "model_candidate": "xgboost",
            }
        )

        mlflow.log_params(
            {
                "n_folds": report["n_folds"],
                "n_rows": report["n_rows"],
                "min_skill": gate["min_skill"],
                "min_folds_won_pct": gate["min_folds_won_pct"],
            }
        )

        metrics = {}
        for name, result in report["results"].items():
            for metric in ("rmse", "mae", "r2", "skill_vs_persistence"):
                value = result.get(metric)
                if value is not None:
                    metrics[f"{name}_{metric}"] = float(value)

        metrics.update(
            {
                "promotion_gate_passed": int(gate["promote"]),
                "promotion_skill": float(gate["skill"]),
                "promotion_folds_won_pct": float(gate["folds_won_pct"]),
                "promotion_skill_ci90_lower": float(gate["skill_ci90"][0]),
                "promotion_skill_ci90_upper": float(gate["skill_ci90"][1]),
            }
        )

        mlflow.log_metrics(metrics)
        mlflow.log_dict(report, "training_report.json")
