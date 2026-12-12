"""Unit tests for Classical ML forecasting models and statistical CLI extensions."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ts_forecasting_benchmark.data import RollingWindow
from ts_forecasting_benchmark.models.ml import (
    build_feature_config,
    build_mlforecast,
    evaluate_ml_validation,
    fit_mlforecast,
    predict_rolling_windows,
)


def _load_analyze_module():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "analyze_benchmark_statistics.py"
    )
    spec = importlib.util.spec_from_file_location("analyze_benchmark_statistics", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_synthetic_series(n_points: int = 240, freq: str = "1h") -> pd.DataFrame:
    ds = pd.date_range("2022-01-01", periods=n_points, freq=freq)
    t = np.arange(n_points, dtype=np.float64)
    y = np.sin(2.0 * np.pi * t / 24.0) + 0.01 * t
    return pd.DataFrame({"unique_id": "OT", "ds": ds, "y": y})


class TestMLModels(unittest.TestCase):
    def test_build_feature_config_scales_by_frequency_and_season(self) -> None:
        cfg_1h = build_feature_config(season_length=24, freq="1h", lag_profile="compact")
        cfg_15m = build_feature_config(season_length=96, freq="15min", lag_profile="seasonal")
        cfg_10m = build_feature_config(
            season_length=144, freq="10min", use_lag_transforms=False, target_transform="diff_1"
        )

        self.assertEqual(cfg_1h["date_features"], ["hour", "dayofweek"])
        self.assertEqual(cfg_15m["date_features"], ["hour", "minute", "dayofweek"])
        self.assertEqual(cfg_10m["date_features"], ["hour", "minute", "dayofweek"])

        self.assertEqual(max(cfg_1h["lags"]), 48)
        self.assertEqual(max(cfg_15m["lags"]), 7 * 96)
        self.assertIsNotNone(cfg_15m["lag_transforms"])
        self.assertIsNone(cfg_10m["lag_transforms"])
        self.assertIsNotNone(cfg_10m["target_transforms"])
        self.assertGreater(cfg_15m["min_context"], max(cfg_15m["lags"]))

    def test_batched_rolling_prediction_matches_single_window(self) -> None:
        df = _make_synthetic_series(n_points=220, freq="1h")
        train_df = df.iloc[:180].reset_index(drop=True)
        horizon = 6

        windows: list[RollingWindow] = []
        for idx, offset in enumerate([0, 6, 12]):
            origin = 180 + offset
            windows.append(
                RollingWindow(
                    window_idx=idx,
                    start_offset=offset,
                    cutoff_ds=pd.Timestamp(df["ds"].iloc[origin - 1]),
                    context_df=df.iloc[:origin].reset_index(drop=True),
                    target_df=df.iloc[origin : origin + horizon].reset_index(drop=True),
                )
            )

        for model_name in ("LightGBM", "Ridge"):
            extra = (
                {"n_estimators": 20, "num_leaves": 15, "min_child_samples": 5}
                if model_name == "LightGBM"
                else {"alpha": 1.0}
            )
            for target_transform in ("none", "diff_1"):
                for strategy in ("direct", "recursive"):
                    params = {
                        "lag_profile": "compact",
                        "use_lag_transforms": True,
                        "target_transform": target_transform,
                        **extra,
                    }
                    mlf, min_ctx = build_mlforecast(
                        model_name=model_name,
                        freq="1h",
                        season_length=24,
                        params=params,
                        seed=42,
                    )
                    fit_mlforecast(mlf, train_df, horizon=horizon, strategy=strategy)

                    batched_preds = predict_rolling_windows(
                        mlf=mlf,
                        windows=windows,
                        horizon=horizon,
                        model_name=model_name,
                        min_context=min_ctx,
                    )
                    self.assertEqual(len(batched_preds), len(windows))

                    for win, b_pred in zip(windows, batched_preds, strict=True):
                        single_df = mlf.predict(h=horizon, new_df=win.context_df.tail(min_ctx))
                        s_pred = single_df[model_name].to_numpy(dtype=np.float64)
                        np.testing.assert_allclose(b_pred, s_pred, atol=1e-10)

    def test_evaluate_ml_validation_is_finite_and_isolated(self) -> None:
        df = _make_synthetic_series(n_points=240, freq="1h")
        train_df = df.iloc[:180].reset_index(drop=True)
        val_df = df.iloc[180:216].reset_index(drop=True)
        horizon = 12

        for model_name, params in (
            (
                "LightGBM",
                {
                    "lag_profile": "compact",
                    "use_lag_transforms": True,
                    "target_transform": "none",
                    "n_estimators": 20,
                    "num_leaves": 15,
                    "min_child_samples": 5,
                },
            ),
            (
                "Ridge",
                {
                    "lag_profile": "compact",
                    "use_lag_transforms": False,
                    "target_transform": "diff_1",
                    "alpha": 1.0,
                },
            ),
        ):
            mse = evaluate_ml_validation(
                train_df=train_df,
                val_df=val_df,
                horizon=horizon,
                freq="1h",
                season_length=24,
                model_name=model_name,
                params=params,
                strategy="direct",
                seed=42,
            )
            self.assertTrue(np.isfinite(mse))
            self.assertGreaterEqual(mse, 0.0)

    def test_analyze_statistics_multiple_additional_dirs_and_duplicate_check(self) -> None:
        mod = _load_analyze_module()
        orig_argv = sys.argv
        try:
            sys.argv = [
                "analyze_benchmark_statistics.py",
                "--additional-metrics-dir",
                "results/metrics/ets",
                "--additional-metrics-dir",
                "results/metrics/ml",
            ]
            args = mod.parse_args()
        finally:
            sys.argv = orig_argv

        self.assertEqual(
            args.additional_metrics_dir,
            [Path("results/metrics/ets"), Path("results/metrics/ml")],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root1 = Path(tmpdir) / "r1"
            root2 = Path(tmpdir) / "r2"
            root1.mkdir()
            root2.mkdir()
            row = {
                "Dataset": "ETTh1",
                "Horizon": 96,
                "Window_Idx": 0,
                "Cutoff_ds": "2018-01-01 00:00:00",
                "Model": "LightGBM",
                "Paradigm": "Classical ML",
                "MSE": 0.1,
                "MAE": 0.2,
                "RMSE": 0.316,
            }
            pd.DataFrame([row]).to_csv(root1 / "window_metrics.csv", index=False)
            pd.DataFrame([{**row, "Model": "Ridge"}]).to_csv(
                root2 / "window_metrics.csv", index=False
            )
            loaded = mod.load_window_metrics([root1, root2])
            self.assertEqual(len(loaded), 2)

            pd.DataFrame([row]).to_csv(root2 / "window_metrics.csv", index=False)
            with self.assertRaises(ValueError):
                mod.load_window_metrics([root1, root2])


if __name__ == "__main__":
    unittest.main()
