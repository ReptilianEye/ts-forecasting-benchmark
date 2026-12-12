"""Classical ML forecasting models (LightGBM and Ridge) via mlforecast."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd
from mlforecast.target_transforms import Differences
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ts_forecasting_benchmark.data import RollingWindow

ML_MODELS: tuple[str, ...] = ("LightGBM", "Ridge")
MLStrategy = Literal["direct", "recursive"]

DEFAULT_ML_PARAMS: dict[str, dict[str, Any]] = {
    "LightGBM": {
        "lag_profile": "seasonal",
        "use_lag_transforms": True,
        "target_transform": "none",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    "Ridge": {
        "lag_profile": "seasonal",
        "use_lag_transforms": True,
        "target_transform": "none",
        "alpha": 1.0,
    },
}

_CANONICAL_NAMES = {name.lower(): name for name in ML_MODELS}


def canonical_ml_name(model_name: str) -> str:
    """Resolve canonical ML model name ('LightGBM' or 'Ridge')."""
    resolved = _CANONICAL_NAMES.get(model_name.lower())
    if resolved is None:
        raise ValueError(f"Unknown ML model '{model_name}'. Expected one of {ML_MODELS}.")
    return resolved


def load_ml_params(params_path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load tuned ML hyperparameters from a YAML file produced by tune_optuna.py."""
    if params_path is None:
        return {}
    path = Path(params_path)
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models_section = raw.get("models", {})
    out: dict[str, dict[str, Any]] = {}
    for key, entry in models_section.items():
        if isinstance(entry, dict) and "params" in entry and isinstance(entry["params"], dict):
            out[key] = dict(entry["params"])
        elif isinstance(entry, dict):
            out[key] = dict(entry)
    return out


def build_feature_config(
    season_length: int,
    freq: str,
    lag_profile: str = "seasonal",
    use_lag_transforms: bool = True,
    target_transform: str = "none",
) -> dict[str, Any]:
    """Build frequency-aware lags, rolling statistics, date features, and target transforms."""
    s = max(1, int(season_length))
    if lag_profile == "compact":
        raw_lags = [1, 2, 3, s // 4, s // 2, s, 2 * s]
    elif lag_profile == "seasonal":
        raw_lags = [1, 2, 3, 4, 6, s // 4, s // 2, s, 2 * s, 3 * s, 7 * s]
    elif lag_profile == "extended":
        raw_lags = [*range(1, 13), s // 2, s, 2 * s, 3 * s, 4 * s, 7 * s]
    else:
        raise ValueError(
            f"Unknown lag_profile '{lag_profile}'. Expected 'compact', 'seasonal', or 'extended'."
        )

    lags = sorted({lag for lag in raw_lags if lag >= 1})

    if use_lag_transforms:
        short_win = max(3, s // 4)
        long_win = max(short_win + 1, s)
        lag_transforms = {
            1: [
                RollingMean(window_size=short_win),
                RollingStd(window_size=short_win),
                RollingMean(window_size=long_win),
                RollingStd(window_size=long_win),
            ]
        }
        max_roll = long_win
    else:
        lag_transforms = None
        max_roll = 0

    freq_lower = freq.lower()
    if "min" in freq_lower or freq_lower.endswith("t") or freq_lower.endswith("s"):
        date_features = ["hour", "minute", "dayofweek"]
    else:
        date_features = ["hour", "dayofweek"]

    if target_transform == "diff_1":
        target_transforms: list[Any] | None = [Differences([1])]
        diff_order = 1
    elif target_transform == "none":
        target_transforms = None
        diff_order = 0
    else:
        raise ValueError(
            f"Unknown target_transform '{target_transform}'. Expected 'none' or 'diff_1'."
        )

    min_context = max(lags) + max_roll + diff_order + 16
    return {
        "lags": lags,
        "lag_transforms": lag_transforms,
        "date_features": date_features,
        "target_transforms": target_transforms,
        "min_context": min_context,
    }


def make_estimator(model_name: str, params: dict[str, Any], seed: int = 42) -> Any:
    """Instantiate LightGBM or standardized Ridge regressor."""
    canonical = canonical_ml_name(model_name)
    merged = {**DEFAULT_ML_PARAMS[canonical], **params}

    if canonical == "LightGBM":
        return lgb.LGBMRegressor(
            n_estimators=int(merged["n_estimators"]),
            learning_rate=float(merged["learning_rate"]),
            num_leaves=int(merged["num_leaves"]),
            min_child_samples=int(merged["min_child_samples"]),
            colsample_bytree=float(merged["colsample_bytree"]),
            reg_lambda=float(merged["reg_lambda"]),
            random_state=seed,
            # Single-threaded LightGBM avoids OpenMP barrier contention across sequential direct fits.
            n_jobs=1,
            verbosity=-1,
            force_col_wise=True,
        )

    return make_pipeline(
        StandardScaler(),
        Ridge(alpha=float(merged["alpha"]), random_state=seed),
    )


def build_mlforecast(
    model_name: str,
    freq: str,
    season_length: int,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[MLForecast, int]:
    """Create a configured MLForecast pipeline and minimum required context length."""
    canonical = canonical_ml_name(model_name)
    merged = {**DEFAULT_ML_PARAMS[canonical], **(params or {})}
    feature_cfg = build_feature_config(
        season_length=season_length,
        freq=freq,
        lag_profile=str(merged["lag_profile"]),
        use_lag_transforms=bool(merged["use_lag_transforms"]),
        target_transform=str(merged["target_transform"]),
    )
    estimator = make_estimator(canonical, merged, seed=seed)
    mlf = MLForecast(
        models={canonical: estimator},
        freq=freq,
        lags=feature_cfg["lags"],
        lag_transforms=feature_cfg["lag_transforms"],
        date_features=feature_cfg["date_features"],
        target_transforms=feature_cfg["target_transforms"],
    )
    return mlf, int(feature_cfg["min_context"])


def fit_mlforecast(
    mlf: MLForecast,
    train_df: pd.DataFrame,
    horizon: int,
    strategy: MLStrategy = "direct",
) -> MLForecast:
    """Fit MLForecast in direct (max_horizon=H) or recursive (max_horizon=None) mode."""
    if strategy == "direct":
        max_horizon: int | None = int(horizon)
    elif strategy == "recursive":
        max_horizon = None
    else:
        raise ValueError(f"Unknown ML strategy '{strategy}'. Expected 'direct' or 'recursive'.")

    return mlf.fit(
        train_df,
        static_features=[],
        max_horizon=max_horizon,
        dropna=True,
    )


def predict_rolling_windows(
    mlf: MLForecast,
    windows: Sequence[RollingWindow],
    horizon: int,
    model_name: str,
    min_context: int,
) -> list[np.ndarray]:
    """Generate H-step predictions for each rolling window using only pre-cutoff context."""
    canonical = canonical_ml_name(model_name)
    if not windows:
        return []

    batched_dfs = []
    for win in windows:
        ctx = win.context_df.tail(min_context).copy()
        ctx["unique_id"] = f"win_{win.window_idx:04d}"
        batched_dfs.append(ctx)

    batched_ctx = pd.concat(batched_dfs, ignore_index=True)
    preds_df = mlf.predict(h=horizon, new_df=batched_ctx)

    preds_by_uid = {
        uid: grp[canonical].to_numpy(dtype=np.float64)
        for uid, grp in preds_df.groupby("unique_id", sort=False)
    }
    return [preds_by_uid[f"win_{win.window_idx:04d}"] for win in windows]


def evaluate_ml_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    horizon: int,
    freq: str,
    season_length: int,
    model_name: str,
    params: dict[str, Any],
    strategy: MLStrategy = "direct",
    seed: int = 42,
) -> float:
    """Fit on train_df only and evaluate MSE over non-overlapping rolling validation windows."""
    if horizon < 1 or len(val_df) < horizon:
        raise ValueError("Validation split must contain at least one full positive horizon")

    canonical = canonical_ml_name(model_name)
    mlf, min_context = build_mlforecast(
        model_name=canonical,
        freq=freq,
        season_length=season_length,
        params=params,
        seed=seed,
    )
    train_sorted = train_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    val_sorted = val_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    fit_mlforecast(mlf, train_sorted, horizon=horizon, strategy=strategy)

    history_df = pd.concat([train_sorted, val_sorted], ignore_index=True)
    val_dates = np.sort(val_sorted["ds"].unique())
    n_train_dates = int(train_sorted["ds"].nunique())
    full_dates = np.sort(history_df["ds"].unique())

    windows: list[RollingWindow] = []
    for win_idx, offset in enumerate(range(0, len(val_dates) - horizon + 1, horizon)):
        origin_idx = n_train_dates + offset
        ctx_start = max(0, origin_idx - min_context)
        ctx_dates = full_dates[ctx_start:origin_idx]
        tgt_dates = val_dates[offset : offset + horizon]
        context_df = (
            history_df[history_df["ds"].isin(ctx_dates)]
            .sort_values(["unique_id", "ds"])
            .reset_index(drop=True)
        )
        target_df = (
            val_sorted[val_sorted["ds"].isin(tgt_dates)]
            .sort_values(["unique_id", "ds"])
            .reset_index(drop=True)
        )
        windows.append(
            RollingWindow(
                window_idx=win_idx,
                start_offset=offset,
                cutoff_ds=pd.Timestamp(ctx_dates[-1]),
                context_df=context_df,
                target_df=target_df,
            )
        )

    preds = predict_rolling_windows(
        mlf=mlf,
        windows=windows,
        horizon=horizon,
        model_name=canonical,
        min_context=min_context,
    )
    y_true = np.concatenate([w.target_df["y"].to_numpy(dtype=np.float64) for w in windows])
    y_pred = np.concatenate([p[:horizon] for p in preds])
    return float(np.mean((y_true - y_pred) ** 2))
