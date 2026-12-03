"""Statistical forecasting baselines."""

import numpy as np
from statsforecast.models import AutoETS

from ts_forecasting_benchmark.data import SEASON_LENGTHS, SPLIT_CONFIGS


def resolve_season_length(dataset: str, freq: str) -> int:
    configs = {name.lower(): config for name, config in SPLIT_CONFIGS.items()}
    return int(configs.get(dataset.lower(), {}).get("season_length", SEASON_LENGTHS.get(freq, 24)))


def fit_ets(history: np.ndarray, season_length: int, model: str, damped: bool) -> AutoETS:
    """Fit additive ETS on the most recent observations available at the cutoff."""
    context_size = max(512, 3 * season_length)
    return AutoETS(season_length=season_length, model=model, damped=damped).fit(
        history[-context_size:]
    )


def select_ets(
    train: np.ndarray, validation: np.ndarray, horizon: int, season_length: int
) -> tuple[dict, float]:
    """Select an ETS structure by MSE on non-overlapping validation windows."""
    if horizon < 1 or len(validation) < horizon:
        raise ValueError("Validation split must contain at least one full positive horizon")
    candidates = [("ANN", False), ("AAN", True)]
    if season_length > 1 and len(train) >= 3 * season_length:
        candidates.append(("ANA", False))
    history = np.concatenate([train, validation])
    results = []
    for model, damped in candidates:
        params = {"season_length": season_length, "model": model, "damped": damped}
        errors = []
        for offset in range(0, len(validation) - horizon + 1, horizon):
            cutoff = len(train) + offset
            prediction = fit_ets(history[:cutoff], **params).predict(h=horizon)["mean"]
            errors.append(np.mean((validation[offset : offset + horizon] - prediction) ** 2))
        loss = float(np.mean(errors))
        if np.isfinite(loss):
            results.append((params, loss))
    if not results:
        raise ValueError("No ETS structure produced finite validation loss")
    return min(results, key=lambda result: result[1])
