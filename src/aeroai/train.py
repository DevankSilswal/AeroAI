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
import logging
import socket
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from aeroai.config import ROOT
from aeroai.timeutil import IST

logger = logging.getLogger(__name__)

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
    y,
    p_model,
    p_base,
    block: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.10,
    dates=None,
) -> tuple[float, float]:
    """Date-aware moving-block bootstrap CI for relative RMSE skill.

    Blocks never cross missing calendar dates. When dates are omitted,
    observations are treated as consecutive daily observations for compatibility
    with existing tests and callers.
    """
    y, pm, pb = (np.asarray(v, dtype=float).reshape(-1) for v in (y, p_model, p_base))

    if not (len(y) == len(pm) == len(pb)):
        raise ValueError("y and prediction arrays must have equal lengths.")
    if block < 1 or n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid bootstrap parameters.")

    if dates is None:
        dt = pd.date_range("2000-01-01", periods=len(y), freq="D")
    else:
        dt = pd.DatetimeIndex(pd.to_datetime(dates))
        if len(dt) != len(y):
            raise ValueError("dates must have the same length as predictions.")

    valid = np.isfinite(y) & np.isfinite(pm) & np.isfinite(pb) & ~dt.isna()
    y, pm, pb, dt = y[valid], pm[valid], pb[valid], dt[valid]

    if len(y) < 2:
        return -1.0, 1.0

    order = np.argsort(dt.asi8, kind="stable")
    y, pm, pb, dt = y[order], pm[order], pb[order], dt[order]

    model_sq_error = (y - pm) ** 2
    base_sq_error = (y - pb) ** 2

    # Split observations wherever a calendar day is missing.
    gaps = np.flatnonzero(np.diff(dt.asi8) != pd.Timedelta(days=1).value) + 1
    segments = np.split(np.arange(len(y)), gaps)

    blocks = []
    for segment in segments:
        if len(segment) >= block:
            blocks.extend(segment[i : i + block] for i in range(len(segment) - block + 1))
        elif len(segment):
            blocks.append(segment)

    if not blocks:
        return -1.0, 1.0

    rng = np.random.default_rng(seed)
    skills = []

    for _ in range(n_boot):
        sampled = []
        sampled_size = 0

        while sampled_size < len(y):
            chunk = blocks[int(rng.integers(0, len(blocks)))]
            sampled.append(chunk)
            sampled_size += len(chunk)

        idx = np.concatenate(sampled)[: len(y)]
        base_rmse = np.sqrt(base_sq_error[idx].mean())
        model_rmse = np.sqrt(model_sq_error[idx].mean())

        if base_rmse <= 1e-12:
            skills.append(0.0 if model_rmse <= 1e-12 else -1.0)
        else:
            skills.append(1.0 - model_rmse / base_rmse)

    lo, hi = np.quantile(skills, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _xgb(cfg: dict, params: dict | None = None) -> XGBRegressor:
    """Create a reproducible XGBoost regressor."""
    defaults = {
        "n_estimators": 500,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 2.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    }
    defaults.update(params or {})

    return XGBRegressor(
        **defaults,
        objective="reg:squarederror",
        tree_method="hist",
        device=cfg["training"].get("device", "cpu"),
        random_state=cfg["training"]["seed"],
        n_jobs=-1,
    )


def _tune_xgb(X: pd.DataFrame, y: pd.Series, cfg: dict) -> dict:
    """Tune on two expanding chronological validation windows.

    The outer evaluation fold is never used to select its own parameters.
    """
    candidates = [
        {
            "max_depth": 2,
            "learning_rate": 0.02,
            "n_estimators": 700,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
        {
            "max_depth": 2,
            "learning_rate": 0.04,
            "n_estimators": 450,
            "min_child_weight": 5,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.1,
            "gamma": 0.0,
        },
        {
            "max_depth": 2,
            "learning_rate": 0.06,
            "n_estimators": 300,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.9,
            "reg_lambda": 5.0,
            "reg_alpha": 0.0,
            "gamma": 0.1,
        },
        {
            "max_depth": 3,
            "learning_rate": 0.02,
            "n_estimators": 700,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.9,
            "reg_lambda": 5.0,
            "reg_alpha": 0.1,
            "gamma": 0.0,
        },
        {
            "max_depth": 3,
            "learning_rate": 0.03,
            "n_estimators": 500,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
        {
            "max_depth": 3,
            "learning_rate": 0.04,
            "n_estimators": 450,
            "min_child_weight": 5,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 5.0,
            "reg_alpha": 0.1,
            "gamma": 0.0,
        },
        {
            "max_depth": 3,
            "learning_rate": 0.06,
            "n_estimators": 300,
            "min_child_weight": 3,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "reg_lambda": 10.0,
            "reg_alpha": 0.0,
            "gamma": 0.1,
        },
        {
            "max_depth": 4,
            "learning_rate": 0.02,
            "n_estimators": 700,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 10.0,
            "reg_alpha": 0.1,
            "gamma": 0.0,
        },
        {
            "max_depth": 4,
            "learning_rate": 0.03,
            "n_estimators": 500,
            "min_child_weight": 3,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 2.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
        {
            "max_depth": 4,
            "learning_rate": 0.05,
            "n_estimators": 400,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.9,
            "reg_lambda": 5.0,
            "reg_alpha": 0.1,
            "gamma": 0.1,
        },
        # Retain the best configuration from the previous tuning round.
        {
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 500,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
        # Include the original model as a reference candidate.
        {
            "max_depth": 4,
            "learning_rate": 0.03,
            "n_estimators": 400,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        },
    ]

    order = np.argsort(pd.DatetimeIndex(X.index).asi8, kind="stable")
    X = X.iloc[order]
    y = y.iloc[order]

    n = len(X)
    # Two chronological validation windows; each validation window is
    # strictly later than the data used to fit its corresponding model.
    split_specs = [(0.65, 0.80), (0.80, 1.00)]
    splits = []

    for train_fraction, validation_end_fraction in split_specs:
        train_end = int(n * train_fraction)
        validation_end = int(n * validation_end_fraction)

        if train_end >= 100 and validation_end - train_end >= 25:
            splits.append((train_end, validation_end))

    if not splits:
        return candidates[4].copy()

    best_params = candidates[4].copy()
    best_score = float("inf")

    for params in candidates:
        scores = []

        for train_end, validation_end in splits:
            X_fit = X.iloc[:train_end]
            y_fit = y.iloc[:train_end]
            X_val = X.iloc[train_end:validation_end]
            y_val = y.iloc[train_end:validation_end]

            model = _xgb(cfg, params)
            model.fit(X_fit, y_fit)
            predictions = model.predict(X_val)
            scores.append(rmse(y_val, predictions))

        score = float(np.mean(scores))

        if score < best_score:
            best_score = score
            best_params = params.copy()

    return best_params


def _ridge() -> object:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))


def _fit_predict(
    name: str,
    Xtr: pd.DataFrame,
    ytr: pd.Series,
    Xte: pd.DataFrame,
    cfg: dict,
    params: dict | None = None,
) -> np.ndarray:
    if name == "persistence":
        return Xte["AQI"].to_numpy()

    if name == "climatology":
        month_tr = (Xtr.index + pd.Timedelta(days=1)).month
        means = ytr.groupby(month_tr).mean()
        month_te = (Xte.index + pd.Timedelta(days=1)).month
        return pd.Series(month_te).map(means).fillna(ytr.mean()).to_numpy()

    if name == "xgboost":
        selected_params = params or _tune_xgb(Xtr, ytr, cfg)
        model = _xgb(cfg, selected_params)
    else:
        model = _ridge()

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
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict,
    sub_targets: pd.DataFrame | None = None,
) -> dict:
    """Compare baselines and tuned XGBoost on identical walk-forward folds."""
    t = cfg["training"]
    lab = y.notna() & X["AQI"].notna()

    X = X.loc[lab].sort_index()
    y = y.loc[lab].sort_index()

    if sub_targets is not None:
        sub_targets = sub_targets.reindex(X.index)

    folds = make_folds(
        X.index,
        t["n_splits"],
        t["test_days"],
        t["min_train_days"],
    )

    names = ["persistence", "climatology", "ridge", "xgboost"]
    if sub_targets is not None:
        names.append("xgb_subindex")

    oof = {name: [] for name in names}
    fold_rmse = {name: [] for name in names}
    fold_mae = {name: [] for name in names}
    fold_r2 = {name: [] for name in names}
    fold_ranges = []
    idx_all = []
    y_all = []
    tuned_params_by_fold = []

    for fold_number, (tr, te) in enumerate(folds, start=1):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        Xte, yte = X.iloc[te], y.iloc[te]

        fold_ranges.append(
            {
                "fold": fold_number,
                "train_start": str(Xtr.index.min().date()),
                "train_end": str(Xtr.index.max().date()),
                "train_rows": int(len(Xtr)),
                "test_start": str(Xte.index.min().date()),
                "test_end": str(Xte.index.max().date()),
                "test_rows": int(len(Xte)),
            }
        )
        idx_all.append(Xte.index)
        y_all.append(yte.to_numpy())

        selected_params = _tune_xgb(Xtr, ytr, cfg)
        tuned_params_by_fold.append({"fold": fold_number, "params": selected_params})

        for name in names:
            if name == "xgb_subindex":
                predictions = _subindex_predict(Xtr, Xte, sub_targets.iloc[tr], cfg)
            else:
                predictions = _fit_predict(
                    name,
                    Xtr,
                    ytr,
                    Xte,
                    cfg,
                    params=selected_params if name == "xgboost" else None,
                )

            oof[name].append(predictions)
            fold_rmse[name].append(rmse(yte, predictions))
            fold_mae[name].append(float(mean_absolute_error(yte, predictions)))
            fold_r2[name].append(
                float(r2_score(yte, predictions)) if len(yte) >= 2 else float("nan")
            )

    y_cat = np.concatenate(y_all)
    idx_cat = pd.DatetimeIndex(np.concatenate([idx.to_numpy() for idx in idx_all]))
    seasons = pd.Series((idx_cat + pd.Timedelta(days=1)).month).map(SEASONS).to_numpy()

    results = {}

    for name in names:
        predictions = np.concatenate(oof[name])
        valid = np.isfinite(predictions)

        results[name] = {
            "rmse": rmse(y_cat[valid], predictions[valid]),
            "mae": float(mean_absolute_error(y_cat[valid], predictions[valid])),
            "r2": float(r2_score(y_cat[valid], predictions[valid])),
            "fold_rmse": [round(value, 3) for value in fold_rmse[name]],
            "fold_mae": [round(value, 3) for value in fold_mae[name]],
            "fold_r2": [round(value, 4) for value in fold_r2[name]],
            "by_season_rmse": {
                season: rmse(
                    y_cat[valid & (seasons == season)],
                    predictions[valid & (seasons == season)],
                )
                for season in sorted(set(seasons))
                if (valid & (seasons == season)).sum() > 5
            },
        }

    results["xgboost"]["tuning"] = {
        "method": "12 candidates; two expanding chronological validation windows",
        "fold_parameters": tuned_params_by_fold,
    }

    base_rmse = results["persistence"]["rmse"]
    baseline_fold_scores = np.asarray(fold_rmse["persistence"])

    for name in names:
        results[name]["skill_vs_persistence"] = 1 - results[name]["rmse"] / base_rmse
        if name == "persistence":
            results[name]["folds_won_pct"] = 0.0
        else:
            scores = np.asarray(fold_rmse[name])
            results[name]["folds_won_pct"] = float(np.mean(scores < baseline_fold_scores))

    xgb_fold_scores = np.asarray(fold_rmse["xgboost"])
    wins = float(np.mean(xgb_fold_scores < baseline_fold_scores))

    ci_lo, ci_hi = skill_ci(
        y_cat,
        np.concatenate(oof["xgboost"]),
        np.concatenate(oof["persistence"]),
        seed=t["seed"],
        dates=idx_cat,
    )

    gate = {
        "skill": results["xgboost"]["skill_vs_persistence"],
        "min_skill": t["min_skill"],
        "folds_won_pct": wins,
        "min_folds_won_pct": t["min_folds_won_pct"],
        "skill_ci90": [round(ci_lo, 4), round(ci_hi, 4)],
        "ci_method": "calendar_contiguous_moving_block_bootstrap",
        "promote": bool(
            results["xgboost"]["skill_vs_persistence"] >= t["min_skill"]
            and wins >= t["min_folds_won_pct"]
            and ci_lo > 0
        ),
    }

    return {
        "evaluated_at_ist": datetime.now(IST).isoformat(),
        "dataset": "CPCB hourly -> daily CPCB-method AQI + hourly intraday & weather features",
        "target_definition": "AQI(t+1): next calendar day official-method CPCB daily AQI",
        "forecast_horizon": "next_day (+1d / 24h daily CPCB AQI)",
        "train_start": str(X.index.min().date()),
        "train_end": str(X.index.max().date()),
        "eval_start": str(idx_cat.min().date()),
        "eval_end": str(idx_cat.max().date()),
        "n_folds": len(folds),
        "n_rows": int(len(X)),
        "n_eval_rows": int(len(y_cat)),
        "n_features": int(X.shape[1]),
        "features": list(X.columns),
        "fold_ranges": fold_ranges,
        "results": results,
        "gate": gate,
    }


def fit_and_save_champion(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict,
    report: dict,
    model_dir: Path,
    data_end: str,
) -> Path:
    """Tune on historical data, fit the final model, and save native XGBoost JSON."""
    lab = y.notna() & X["AQI"].notna()
    X_train, y_train = X.loc[lab], y.loc[lab]

    best_params = _tune_xgb(X_train, y_train, cfg)
    model = _xgb(cfg, best_params)
    model.fit(X_train, y_train)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.json"
    model.save_model(model_path)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    now_local = datetime.now(IST)

    meta = {
        "model_name": "xgboost",
        "model_version": f"v2-{data_end}-{model_sha[:8]}",
        "trained_at": now_local.isoformat(),
        "trained_at_utc": now_local.astimezone(timezone.utc).isoformat(),
        "timezone": "Asia/Kolkata",
        "features": list(X.columns),
        "target": "AQI next day (CPCB method, daily)",
        "forecast_horizon": "next_day (+1d / 24h daily CPCB AQI)",
        "prediction_type": "model_estimate",
        "train_start": str(X_train.index.min().date()),
        "train_end": str(X_train.index.max().date()),
        "data_end": data_end,
        "train_rows": int(lab.sum()),
        "seed": int(cfg["training"]["seed"]),
        "xgboost_params": best_params,
        "metrics": {key: report["results"][key] for key in ("xgboost", "persistence")},
        "gate": report["gate"],
        "model_sha256": model_sha,
    }

    (model_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, default=str),
        encoding="utf-8",
    )
    return model_path


def generate_performance_report(report: dict, metadata: dict | None = None) -> str:
    """Create an honest Markdown performance report comparing XGBoost against baselines."""
    res = report.get("results", {})
    gate = report.get("gate", {})
    xgb = res.get("xgboost", {})
    pers = res.get("persistence", {})
    ridge = res.get("ridge", {})

    lines = [
        "# AeroAI Model Performance Report",
        "",
        f"- **Evaluated at (IST):** {report.get('evaluated_at_ist', 'N/A')}",
        f"- **Dataset:** {report.get('dataset', 'CPCB site_5594')}",
        f"- **Target definition:** {report.get('target_definition', 'AQI(t+1)')}",
        f"- **Forecast horizon:** {report.get('forecast_horizon', 'next_day (+1d / 24h)')}",
        f"- **Full labelled history:** {report.get('train_start', 'N/A')} -> "
        f"{report.get('train_end', 'N/A')} ({report.get('n_rows', 'N/A')} days)",
        f"- **Walk-forward evaluation window:** {report.get('eval_start', 'N/A')} -> "
        f"{report.get('eval_end', 'N/A')} ({report.get('n_eval_rows', 'N/A')} "
        f"out-of-sample days across {report.get('n_folds', 'N/A')} folds)",
        f"- **Feature count:** {report.get('n_features', 'N/A')}",
        "",
        "## Model Comparison (Out-of-Sample Walk-Forward)",
        "",
        "| Model | MAE | RMSE | R² | Skill vs Persistence | Folds Won | Fold RMSEs |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, metrics in res.items():
        if not isinstance(metrics, dict):
            continue
        lines.append(
            f"| {name} | {metrics.get('mae', 0):.2f} | {metrics.get('rmse', 0):.2f} | "
            f"{metrics.get('r2', 0):.3f} | {metrics.get('skill_vs_persistence', 0):+.1%} | "
            f"{metrics.get('folds_won_pct', 0):.0%} | {metrics.get('fold_rmse', [])} |"
        )

    lines.extend(
        [
            "",
            "## Plain-Language Metric Guide",
            "",
            "- **MAE (Mean Absolute Error):** Average absolute error in AQI points "
            "(lower is better).",
            "- **RMSE (Root Mean Squared Error):** Error penalizing large misses more heavily "
            "(lower is better).",
            "- **R²:** Fraction of AQI variance explained relative to the mean "
            "(higher is better, max 1.0).",
            "- **Skill vs Persistence:** `1 - RMSE(model) / RMSE(persistence)`. "
            "Positive means the model beats tomorrow = today.",
            "",
            "## Honest Assessment & Promotion Decision",
            "",
            f"- **XGBoost vs Persistence:** XGBoost achieves RMSE {xgb.get('rmse', 0):.2f} "
            f"vs Persistence {pers.get('rmse', 0):.2f} "
            f"({xgb.get('skill_vs_persistence', 0):+.1%} skill, 90% block-bootstrap CI "
            f"{gate.get('skill_ci90', [])}, won {gate.get('folds_won_pct', 0):.0%} of folds).",
        ]
    )
    if ridge:
        lines.append(
            f"- **XGBoost vs Ridge:** Ridge linear baseline achieves RMSE "
            f"{ridge.get('rmse', 0):.2f} "
            f"(MAE {ridge.get('mae', 0):.2f}, R² {ridge.get('r2', 0):.3f})."
        )
    lines.extend(
        [
            f"- **Promotion gate passed:** `{gate.get('promote')}` "
            f"(requires skill >= {gate.get('min_skill')}, "
            f"folds won >= {gate.get('min_folds_won_pct')}, and 90% CI lower bound > 0).",
        ]
    )
    if metadata:
        lines.extend(
            [
                f"- **Candidate / Champion version:** `{metadata.get('model_version', 'N/A')}`",
                f"- **Model SHA256:** `{metadata.get('model_sha256', 'N/A')}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _resolve_mlflow_uri(configured_uri: str | None) -> str | None:
    """Use configured MLflow URI if reachable; else fall back to local sqlite DB."""
    if not configured_uri:
        return None
    parsed = urlparse(configured_uri)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            with socket.create_connection((parsed.hostname, port), timeout=0.5):
                return configured_uri
        except OSError:
            local_db = ROOT / "data" / "mlflow" / "mlflow.db"
            local_db.parent.mkdir(parents=True, exist_ok=True)
            fallback = f"sqlite:///{local_db}"
            logger.warning(
                "MLflow server %s unreachable; falling back to %s", configured_uri, fallback
            )
            return fallback
    return configured_uri


def log_mlflow(
    cfg: dict,
    report: dict,
    model_meta: dict | None = None,
    extra_artifacts: list[Path] | None = None,
) -> str | None:
    """Log walk-forward metrics, promotion decision, and report to MLflow."""
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow is not installed; skipping experiment tracking")
        return None

    settings = cfg.get("mlflow", {})
    tracking_uri = _resolve_mlflow_uri(settings.get("tracking_uri"))
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(settings["experiment"])

    gate = report["gate"]
    with mlflow.start_run(run_name="walk-forward") as run:
        mlflow.set_tags(
            {
                "project": "AeroAI",
                "run_type": "walk_forward_training",
                "promotion_status": str(gate["promote"]),
                "model_type": "xgboost",
                "model_candidate": "xgboost",
                "model_version": str((model_meta or {}).get("model_version", "candidate")),
                "model_checksum": str((model_meta or {}).get("model_sha256", "not_saved")),
                "training_timestamp": str(
                    (model_meta or {}).get("trained_at", report.get("evaluated_at_ist", ""))
                ),
            }
        )

        params: dict[str, object] = {
            "n_folds": report["n_folds"],
            "n_rows": report["n_rows"],
            "n_features": report.get("n_features", len(report.get("features", []))),
            "train_start": report.get("train_start", ""),
            "train_end": report.get("train_end", ""),
            "eval_start": report.get("eval_start", ""),
            "eval_end": report.get("eval_end", ""),
            "forecast_horizon": report.get("forecast_horizon", "next_day"),
            "min_skill": gate["min_skill"],
            "min_folds_won_pct": gate["min_folds_won_pct"],
            "seed": cfg["training"]["seed"],
        }
        if model_meta and isinstance(model_meta.get("xgboost_params"), dict):
            for k, v in model_meta["xgboost_params"].items():
                params[f"xgb_{k}"] = v
        mlflow.log_params(params)

        metrics = {}
        for name, result in report["results"].items():
            for metric in ("rmse", "mae", "r2", "skill_vs_persistence", "folds_won_pct"):
                value = result.get(metric)
                if value is not None:
                    metrics[f"{name}_{metric}"] = float(value)
            for idx, fv in enumerate(result.get("fold_rmse", []), start=1):
                metrics[f"{name}_fold{idx}_rmse"] = float(fv)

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
        if report.get("features"):
            mlflow.log_dict({"features": report["features"]}, "feature_schema.json")
        if model_meta:
            mlflow.log_dict(model_meta, "model_metadata.json")
        for art in extra_artifacts or []:
            if art.exists():
                mlflow.log_artifact(str(art))
        return run.info.run_id
