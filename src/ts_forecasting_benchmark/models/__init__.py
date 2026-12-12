"""Model factories and wrappers for benchmark models.

Paradigms:
1. Statistical Baselines: AutoARIMA, SeasonalNaive, ETS (statsforecast)
2. MLP / Linear (No Attention): NBEATS, NHITS, DLinear (neuralforecast)
3. Attention Transformers: PatchTST, iTransformer (neuralforecast)
4. Hamiltonian Inter-Period Refinement (NeurIPS 2026): HAMSTAR
5. Foundation Models: Chronos-Bolt (Zero-Shot via chronos)
"""

from ts_forecasting_benchmark.models.hamstar import (
    HAMSTAR,
    HAMSTARConfig,
    fit_hamstar,
    get_hamstar_config,
    predict_hamstar,
)

__all__ = [
    "HAMSTAR",
    "HAMSTARConfig",
    "fit_hamstar",
    "get_hamstar_config",
    "predict_hamstar",
]
