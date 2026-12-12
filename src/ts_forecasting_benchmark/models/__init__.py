"""Model factories and wrappers for benchmark models.

Paradigms:
1. Statistical Baselines: AutoARIMA, SeasonalNaive, ETS (statsforecast)
2. MLP / Linear (No Attention): NBEATS, NHITS, DLinear (neuralforecast)
3. Attention Transformers: PatchTST, iTransformer (neuralforecast)
4. Foundation Models: Chronos-Bolt (Zero-Shot via chronos)
5. Classical ML: LightGBM, Ridge (mlforecast)
"""

from ts_forecasting_benchmark.models.ml import (
    ML_MODELS,
    build_feature_config,
    build_mlforecast,
    evaluate_ml_validation,
    fit_mlforecast,
    load_ml_params,
    predict_rolling_windows,
)

__all__ = [
    "ML_MODELS",
    "build_feature_config",
    "build_mlforecast",
    "evaluate_ml_validation",
    "fit_mlforecast",
    "load_ml_params",
    "predict_rolling_windows",
]
