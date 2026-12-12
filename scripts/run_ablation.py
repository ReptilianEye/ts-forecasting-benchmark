#!/usr/bin/env python3
"""Ablation Study Benchmark Runner (Issue #17).

Evaluates controlled architectural and lookback ablations across four axes:
1. linear_decomposition: DLinear (MA in {1, 13, 25, 49}) vs NLinear
2. patchtst_components: PatchTST RevIN, patch_len/stride, encoder_layers in {0, 1, 2, 3}
3. itransformer_variates: iTransformer univariate (n_series=1) vs multivariate (all cols, norm on/off)
4. lookback_window: DLinear, NLinear, PatchTST, iTransformer across L in {96, 192, 336, 512}

Outputs saved to results/metrics/ablation/:
- ablation_results.csv: Aggregated MSE, MAE, RMSE, std, timing, and config metadata
- ablation_window_metrics.csv: Per-window MSE, MAE, RMSE for paired Wilcoxon/DM tests
- residuals/residuals_<Dataset>_H<Horizon>.csv: Step-level predictions & residuals (gitignored)
"""

from __future__ import annotations

import argparse
import logging
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast

from ts_forecasting_benchmark.data import (
    LongBenchmarkData,
    RollingWindow,
    generate_rolling_windows,
    load_long_benchmark,
)
from ts_forecasting_benchmark.evaluation import compute_metrics
from ts_forecasting_benchmark.models.ablation import (
    ABLATION_AXES,
    AblationSpec,
    build_ablation_model,
    get_ablation_specs,
)
from ts_forecasting_benchmark.models.neural import load_best_params
from ts_forecasting_benchmark.utils import get_device, set_seed

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning_fabric").setLevel(logging.ERROR)

DEFAULT_DATASETS = ["ETTh1", "ETTm1", "Weather", "Electricity"]
DEFAULT_HORIZONS = [96, 336]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LTSF ablation study (Issue #17)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="Benchmark datasets to evaluate",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons H",
    )
    parser.add_argument("--target", type=str, default="OT", help="Target column evaluated")
    parser.add_argument(
        "--axes",
        nargs="+",
        choices=list(ABLATION_AXES),
        default=list(ABLATION_AXES),
        help="Ablation axes to execute",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Optional explicit subset of variant IDs (e.g. DLinear_base PatchTST_layers0)",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=None,
        help="Rolling window step size (defaults to horizon H for non-overlapping windows)",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=0,
        help="Maximum rolling windows per (dataset, horizon). Use 0 for all available windows.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Training steps per neural model (matches run_full_benchmark.py default)",
    )
    parser.add_argument(
        "--best-params",
        type=Path,
        default=Path("configs/best_params.yaml"),
        help="Path to Optuna tuned hyperparameters YAML",
    )
    parser.add_argument(
        "--accelerator",
        choices=["cpu", "mps", "cuda"],
        default=get_device().type,
        help="Hardware accelerator for neural models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/metrics/ablation"),
        help="Directory to store ablation metrics and residuals",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (dataset, horizon, variant) combinations already completed in output CSVs",
    )
    parser.add_argument(
        "--skip-residuals",
        action="store_true",
        help="Do not write step-level residual CSV files",
    )
    return parser.parse_args()


def _extract_target_pred(preds_df: pd.DataFrame, target_col: str, model_col: str) -> np.ndarray:
    """Extract target series predictions from a NeuralForecast predict() DataFrame."""
    if "unique_id" in preds_df.columns:
        subset = preds_df.loc[preds_df["unique_id"] == target_col, model_col]
    elif preds_df.index.name == "unique_id" or target_col in preds_df.index:
        subset = preds_df.loc[target_col, model_col]
    else:
        subset = preds_df[model_col]
    return np.asarray(subset, dtype=np.float64).reshape(-1)


def _evaluate_variant_predictions(
    dataset: str,
    horizon: int,
    spec: AblationSpec,
    lookback: int,
    n_series: int,
    windows: Sequence[RollingWindow],
    window_preds: Sequence[np.ndarray],
    fit_time_s: float,
    infer_time_s: float,
    save_residuals: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute summary, per-window metrics, and optional step-level residuals on target series."""
    window_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    all_y_true: list[np.ndarray] = []
    all_y_pred: list[np.ndarray] = []

    for win, y_pred in zip(windows, window_preds, strict=True):
        y_true = win.target_df["y"].to_numpy(dtype=np.float64)
        pred = np.asarray(y_pred, dtype=np.float64)[:horizon]
        if len(pred) != len(y_true):
            raise ValueError(
                f"Prediction length mismatch for {spec.variant_id} on window {win.window_idx}: "
                f"expected {len(y_true)}, got {len(pred)}"
            )

        w_metrics = compute_metrics(y_true, pred)
        window_rows.append(
            {
                "Dataset": dataset,
                "Horizon": horizon,
                "Window_Idx": win.window_idx,
                "Cutoff_ds": str(win.cutoff_ds),
                "Variant": spec.variant_id,
                "Base_Model": spec.base_model,
                "Paradigm": spec.paradigm,
                "MSE": w_metrics["mse"],
                "MAE": w_metrics["mae"],
                "RMSE": w_metrics["rmse"],
            }
        )

        if save_residuals:
            residuals = y_true - pred
            sq_errors = residuals**2
            abs_errors = np.abs(residuals)
            ds_values = win.target_df["ds"].astype(str).to_numpy()
            for step_idx in range(horizon):
                residual_rows.append(
                    {
                        "Dataset": dataset,
                        "Horizon": horizon,
                        "Window_Idx": win.window_idx,
                        "Step": step_idx + 1,
                        "ds": ds_values[step_idx],
                        "Variant": spec.variant_id,
                        "y_true": float(y_true[step_idx]),
                        "y_pred": float(pred[step_idx]),
                        "residual": float(residuals[step_idx]),
                        "sq_error": float(sq_errors[step_idx]),
                        "abs_error": float(abs_errors[step_idx]),
                    }
                )

        all_y_true.append(y_true)
        all_y_pred.append(pred)

    concat_true = np.concatenate(all_y_true)
    concat_pred = np.concatenate(all_y_pred)
    overall = compute_metrics(concat_true, concat_pred)

    win_mses = [r["MSE"] for r in window_rows]
    win_maes = [r["MAE"] for r in window_rows]

    summary_row = {
        "Dataset": dataset,
        "Horizon": horizon,
        "Variant": spec.variant_id,
        "Axes": spec.axes_str,
        "Base_Model": spec.base_model,
        "Paradigm": spec.paradigm,
        "Multivariate": spec.multivariate,
        "Input_Size": lookback,
        "N_Series": n_series,
        "Overrides_JSON": spec.overrides_json,
        "Description": spec.description,
        "Num_Windows": len(windows),
        "MSE": overall["mse"],
        "MAE": overall["mae"],
        "RMSE": overall["rmse"],
        "MSE_Std": float(np.std(win_mses, ddof=1)) if len(win_mses) > 1 else 0.0,
        "MAE_Std": float(np.std(win_maes, ddof=1)) if len(win_maes) > 1 else 0.0,
        "Fit_Time_s": round(fit_time_s, 3),
        "Infer_Time_s": round(infer_time_s, 3),
        "Time (s)": round(fit_time_s + infer_time_s, 3),
    }
    return summary_row, window_rows, residual_rows


def _prepare_train_val(data: LongBenchmarkData) -> pd.DataFrame:
    return (
        pd.concat([data.train_df, data.val_df], ignore_index=True)
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )


def run_single_variant(
    spec: AblationSpec,
    dataset: str,
    horizon: int,
    freq: str,
    target_col: str,
    train_val_uni: pd.DataFrame,
    windows_uni: Sequence[RollingWindow],
    train_val_multi: pd.DataFrame | None,
    windows_multi: Sequence[RollingWindow] | None,
    tuned_by_model: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit one ablation variant on train+val and evaluate across rolling test windows."""
    set_seed(args.seed)

    if spec.multivariate:
        assert train_val_multi is not None and windows_multi is not None
        train_df = train_val_multi
        eval_windows = windows_multi
        n_series = int(train_df["unique_id"].nunique())
    else:
        train_df = train_val_uni
        eval_windows = windows_uni
        n_series = 1

    model = build_ablation_model(
        spec=spec,
        h=horizon,
        max_steps=args.max_steps,
        n_series=n_series,
        accelerator=args.accelerator,
        tuned_by_model=tuned_by_model,
        seed=args.seed,
        quiet=True,
    )
    name = spec.variant_id
    lookback = int(getattr(model, "input_size", 192))

    # 1. Fit once on train+val history before test split
    t_fit0 = time.perf_counter()
    nf = NeuralForecast(models=[model], freq=freq)
    nf.fit(df=train_df, val_size=horizon)
    fit_time = time.perf_counter() - t_fit0

    # 2. Rolling inference across test windows
    t_inf0 = time.perf_counter()
    win_preds: list[np.ndarray] = []

    if spec.base_model != "iTransformer" and not spec.multivariate:
        # Fast batched inference across all windows as independent unique_ids
        batched_dfs = []
        for win in eval_windows:
            ctx_slice = win.context_df.tail(lookback).copy()
            ctx_slice["unique_id"] = f"win_{win.window_idx:04d}"
            batched_dfs.append(ctx_slice)
        batched_ctx = pd.concat(batched_dfs, ignore_index=True)
        preds_df = nf.predict(df=batched_ctx)
        for win in eval_windows:
            uid = f"win_{win.window_idx:04d}"
            win_preds.append(_extract_target_pred(preds_df, uid, name))
    elif spec.multivariate:
        # Slice last `lookback` timestamps per variate and extract target_col predictions
        for win, uni_win in zip(eval_windows, windows_uni, strict=True):
            if win.cutoff_ds != uni_win.cutoff_ds:
                raise ValueError(
                    f"Window alignment mismatch on {dataset} H={horizon} win={win.window_idx}: "
                    f"{win.cutoff_ds} != {uni_win.cutoff_ds}"
                )
            ctx_slice = (
                win.context_df.groupby("unique_id", sort=False)
                .tail(lookback)
                .reset_index(drop=True)
            )
            preds_df = nf.predict(df=ctx_slice)
            win_preds.append(_extract_target_pred(preds_df, target_col, name))
    else:
        # Univariate iTransformer (n_series=1 expects 1 series per predict call)
        for win in eval_windows:
            ctx_slice = win.context_df.tail(lookback)
            preds_df = nf.predict(df=ctx_slice)
            win_preds.append(_extract_target_pred(preds_df, target_col, name))

    infer_time = time.perf_counter() - t_inf0

    # Always score against the univariate target_col windows for exact apples-to-apples MSE/MAE
    return _evaluate_variant_predictions(
        dataset=dataset,
        horizon=horizon,
        spec=spec,
        lookback=lookback,
        n_series=n_series,
        windows=windows_uni,
        window_preds=win_preds,
        fit_time_s=fit_time,
        infer_time_s=infer_time,
        save_residuals=not args.skip_residuals,
    )


def save_checkpoint(rows: list[dict[str, Any]], path: Path) -> None:
    temporary = path.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir: Path = args.output_dir
    residuals_dir = output_dir / "residuals"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_residuals:
        residuals_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = output_dir / "ablation_results.csv"
    window_csv = output_dir / "ablation_window_metrics.csv"

    tuned_by_model = load_best_params(args.best_params)

    summary_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, int, str]] = set()

    if args.resume and summary_csv.exists():
        summary_rows = pd.read_csv(summary_csv).to_dict("records")
        if window_csv.exists():
            saved_w = pd.read_csv(window_csv)
            window_rows = saved_w.to_dict("records")
            counts = saved_w.groupby(["Dataset", "Horizon", "Variant"])["Window_Idx"].agg(
                ["size", "nunique"]
            )
            for r in summary_rows:
                key = (r["Dataset"], int(r["Horizon"]), str(r["Variant"]))
                if key in counts.index and (counts.loc[key] == int(r["Num_Windows"])).all():
                    completed_keys.add((key[0], key[1], key[2].lower()))
        print(f"Resuming ablation study with {len(completed_keys)} completed runs.")

    total_planned = sum(
        len(get_ablation_specs(axes=args.axes, variants=args.variants, dataset=ds))
        for ds in args.datasets
    ) * len(args.horizons)

    print("=" * 84)
    print("ABLATION STUDY BENCHMARK RUNNER (ISSUE #17)")
    print(f"Datasets:     {args.datasets}")
    print(f"Horizons:     {args.horizons}")
    print(f"Axes:         {args.axes}")
    print(f"Variants:     {args.variants or 'all for selected axes'}")
    print(f"Planned Runs: {total_planned} | Max Steps: {args.max_steps} | Seed: {args.seed}")
    print(f"Best Params:  {args.best_params} (exists={args.best_params.exists()})")
    print(f"Accelerator:  {args.accelerator}")
    print("=" * 84)

    t_global0 = time.perf_counter()
    completed_this_session = 0

    for dataset in args.datasets:
        specs_for_dataset = get_ablation_specs(
            axes=args.axes,
            variants=args.variants,
            dataset=dataset,
        )
        if not specs_for_dataset:
            print(f"\nSkipping {dataset}: no matching ablation specs.")
            continue

        print("\n" + "-" * 84)
        print(f"DATASET: {dataset} (Target: {args.target} | Variants: {len(specs_for_dataset)})")
        data_uni = load_long_benchmark(dataset, target_col=args.target, scale=True)
        train_val_uni = _prepare_train_val(data_uni)

        needs_multi = any(s.multivariate for s in specs_for_dataset)
        data_multi: LongBenchmarkData | None = None
        train_val_multi: pd.DataFrame | None = None
        if needs_multi:
            data_multi = load_long_benchmark(dataset, target_col=None, scale=True)
            train_val_multi = _prepare_train_val(data_multi)
            n_vars = int(train_val_multi["unique_id"].nunique())
            print(f"   Multivariate loaded: {n_vars} variates | Freq: {data_uni.freq}")
        else:
            print(f"   Univariate loaded | Freq: {data_uni.freq}")

        for horizon in args.horizons:
            max_win = args.max_windows if args.max_windows and args.max_windows > 0 else None
            windows_uni = generate_rolling_windows(
                data_uni,
                horizon=horizon,
                step_size=args.step_size,
                max_windows=max_win,
            )
            windows_multi = (
                generate_rolling_windows(
                    data_multi,
                    horizon=horizon,
                    step_size=args.step_size,
                    max_windows=max_win,
                )
                if data_multi is not None
                else None
            )

            pending_specs = [
                s
                for s in specs_for_dataset
                if (dataset, horizon, s.variant_id.lower()) not in completed_keys
            ]
            print(
                f"\n  Horizon H={horizon} | K={len(windows_uni)} windows | "
                f"Pending={len(pending_specs)}/{len(specs_for_dataset)}"
            )
            if not pending_specs:
                continue

            pending_lower = {s.variant_id.lower() for s in pending_specs}

            def keep_previous(row, dataset=dataset, horizon=horizon, pending_lower=pending_lower):
                return (
                    row["Dataset"] != dataset
                    or int(row["Horizon"]) != horizon
                    or str(row["Variant"]).lower() not in pending_lower
                )

            summary_rows = [r for r in summary_rows if keep_previous(r)]
            window_rows = [r for r in window_rows if keep_previous(r)]

            res_file = residuals_dir / f"residuals_{dataset}_H{horizon}.csv"
            horizon_residuals: list[dict[str, Any]] = []
            if not args.skip_residuals and args.resume and res_file.exists():
                horizon_residuals = [
                    r for r in pd.read_csv(res_file).to_dict("records") if keep_previous(r)
                ]

            for spec in pending_specs:
                try:
                    s_row, w_rows, r_rows = run_single_variant(
                        spec=spec,
                        dataset=dataset,
                        horizon=horizon,
                        freq=data_uni.freq,
                        target_col=args.target,
                        train_val_uni=train_val_uni,
                        windows_uni=windows_uni,
                        train_val_multi=train_val_multi,
                        windows_multi=windows_multi,
                        tuned_by_model=tuned_by_model,
                        args=args,
                    )
                    summary_rows.append(s_row)
                    window_rows.extend(w_rows)
                    horizon_residuals.extend(r_rows)
                    completed_this_session += 1
                    print(
                        f"    OK {spec.variant_id:27s} -> MSE={s_row['MSE']:.4f} | "
                        f"MAE={s_row['MAE']:.4f} | fit={s_row['Fit_Time_s']:.2f}s "
                        f"inf={s_row['Infer_Time_s']:.2f}s (L={s_row['Input_Size']}, N={s_row['N_Series']})"
                    )
                    # Checkpoint after every completed variant for resilience
                    save_checkpoint(window_rows, window_csv)
                    save_checkpoint(summary_rows, summary_csv)
                except Exception as exc:
                    print(f"    FAIL {spec.variant_id:25s} on {dataset} H={horizon}: {exc}")

            if not args.skip_residuals and horizon_residuals:
                save_checkpoint(horizon_residuals, res_file)

    elapsed = time.perf_counter() - t_global0
    print("\n" + "=" * 84)
    print(
        f"ABLATION RUN COMPLETED: {completed_this_session} runs in {elapsed / 60:.1f} min "
        f"(total rows={len(summary_rows)})"
    )
    print(f"Summary metrics: {summary_csv}")
    print(f"Window metrics:  {window_csv}")
    print("=" * 84)


if __name__ == "__main__":
    main()
