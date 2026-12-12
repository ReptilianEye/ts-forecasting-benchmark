#!/usr/bin/env python3
"""Paired statistical significance analysis for the Ablation Study (Issue #17).

Compares every ablated variant against its designated axis baseline on paired
non-overlapping rolling windows using:
- Wilcoxon signed-rank test (MSE and MAE window losses)
- Diebold-Mariano window test with Newey-West / Bartlett lag truncation (MSE)
- Holm-Bonferroni multiple-testing correction per ablation axis

Outputs saved to results/metrics/ablation/statistical_analysis/:
- ablation_pairwise_tests.csv: Per (Axis, Dataset, Horizon, Baseline, Variant) tests & deltas
- ablation_axis_summary.csv: Aggregated ΔMSE, %ΔMSE, ΔMAE, timing ratio, and win/loss counts
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ts_forecasting_benchmark.data import SPLIT_CONFIGS
from ts_forecasting_benchmark.evaluation import wilcoxon_test
from ts_forecasting_benchmark.evaluation.statistical_tests import diebold_mariano_window_test
from ts_forecasting_benchmark.models.ablation import ABLATION_COMPARISONS

KEY = ["Window_Idx", "Cutoff_ds"]


def holm(pvalues: pd.Series) -> pd.Series:
    ordered = pvalues.dropna().sort_values()
    if ordered.empty:
        return pvalues.copy()
    adjusted = ((len(ordered) - np.arange(len(ordered))) * ordered).cummax().clip(upper=1.0)
    return adjusted.reindex(pvalues.index)


def analyze_ablation(
    summary_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired Wilcoxon and Diebold-Mariano tests for all defined ablation comparisons."""
    summary_lookup = summary_df.set_index(["Dataset", "Horizon", "Variant"])
    rows: list[dict] = []

    for (dataset, horizon), group in windows_df.groupby(["Dataset", "Horizon"]):
        mse_pivot = group.pivot(index=KEY, columns="Variant", values="MSE").sort_index(
            level="Cutoff_ds"
        )
        mae_pivot = group.pivot(index=KEY, columns="Variant", values="MAE").sort_index(
            level="Cutoff_ds"
        )
        cutoffs = mse_pivot.index.get_level_values("Cutoff_ds")
        freq = SPLIT_CONFIGS[dataset]["freq"]
        span = horizon * pd.Timedelta(pd.tseries.frequencies.to_offset(freq))
        gaps = cutoffs.to_series().diff().dropna()
        regular = gaps.nunique() <= 1
        overlap = bool((gaps < span).any())

        for comp in ABLATION_COMPARISONS:
            if comp.baseline not in mse_pivot.columns or comp.variant not in mse_pivot.columns:
                continue

            base_mse = mse_pivot[comp.baseline].to_numpy(dtype=float)
            var_mse = mse_pivot[comp.variant].to_numpy(dtype=float)
            base_mae = mae_pivot[comp.baseline].to_numpy(dtype=float)
            var_mae = mae_pivot[comp.variant].to_numpy(dtype=float)

            if not (np.isfinite(base_mse).all() and np.isfinite(var_mse).all()):
                raise ValueError(
                    f"{dataset} H={horizon}: non-finite window MSE for {comp.baseline} vs {comp.variant}"
                )

            n_windows = len(base_mse)
            # Positive Delta = variant has HIGHER error than baseline (ablation hurt performance)
            # Negative Delta = variant has LOWER error than baseline (variant improved over baseline)
            delta_mse = float(np.mean(var_mse - base_mse))
            mean_base_mse = float(np.mean(base_mse))
            mean_var_mse = float(np.mean(var_mse))
            pct_delta_mse = 100.0 * delta_mse / mean_base_mse if mean_base_mse > 0 else np.nan

            delta_mae = float(np.mean(var_mae - base_mae))
            mean_base_mae = float(np.mean(base_mae))
            mean_var_mae = float(np.mean(var_mae))
            pct_delta_mae = 100.0 * delta_mae / mean_base_mae if mean_base_mae > 0 else np.nan

            dm_res = {"statistic": np.nan, "pvalue": np.nan}
            w_mse_res = {"statistic": np.nan, "pvalue": np.nan}
            w_mae_res = {"statistic": np.nan, "pvalue": np.nan}
            status = "ok"

            if n_windows < 2:
                status = "insufficient windows"
            elif overlap or not regular:
                status = "overlapping or irregular windows"
            else:
                w_mse_res = wilcoxon_test(var_mse, base_mse)
                w_mae_res = wilcoxon_test(var_mae, base_mae)
                try:
                    dm_res = diebold_mariano_window_test(
                        var_mse, base_mse, max_lag=min(5, n_windows // 4)
                    )
                except ValueError as exc:
                    status = str(exc)

            # Timing metadata from summary table
            base_meta = summary_lookup.loc[(dataset, horizon, comp.baseline)]
            var_meta = summary_lookup.loc[(dataset, horizon, comp.variant)]
            base_fit = float(base_meta["Fit_Time_s"])
            var_fit = float(var_meta["Fit_Time_s"])
            base_total = float(base_meta["Time (s)"])
            var_total = float(var_meta["Time (s)"])

            rows.append(
                {
                    "Axis": comp.axis,
                    "Label": comp.label,
                    "Dataset": dataset,
                    "Horizon": int(horizon),
                    "Baseline": comp.baseline,
                    "Variant": comp.variant,
                    "Windows": n_windows,
                    "Baseline_MSE": mean_base_mse,
                    "Variant_MSE": mean_var_mse,
                    "Delta_MSE": delta_mse,
                    "Pct_Delta_MSE": pct_delta_mse,
                    "Baseline_MAE": mean_base_mae,
                    "Variant_MAE": mean_var_mae,
                    "Delta_MAE": delta_mae,
                    "Pct_Delta_MAE": pct_delta_mae,
                    "Baseline_Fit_s": base_fit,
                    "Variant_Fit_s": var_fit,
                    "Fit_Time_Ratio": var_fit / base_fit if base_fit > 0 else np.nan,
                    "Total_Time_Ratio": var_total / base_total if base_total > 0 else np.nan,
                    "DM_Stat": dm_res["statistic"],
                    "DM_p": dm_res["pvalue"],
                    "Wilcoxon_MSE_Stat": w_mse_res["statistic"],
                    "Wilcoxon_MSE_p": w_mse_res["pvalue"],
                    "Wilcoxon_MAE_Stat": w_mae_res["statistic"],
                    "Wilcoxon_MAE_p": w_mae_res["pvalue"],
                    "Status": status,
                }
            )

    pairwise = pd.DataFrame(rows)
    if pairwise.empty:
        return pairwise, pd.DataFrame()

    # Holm-Bonferroni correction within each ablation axis
    for col, out_col in (
        ("DM_p", "DM_Holm_p"),
        ("Wilcoxon_MSE_p", "Wilcoxon_MSE_Holm_p"),
        ("Wilcoxon_MAE_p", "Wilcoxon_MAE_Holm_p"),
    ):
        pairwise[out_col] = pairwise.groupby("Axis")[col].transform(holm)

    pairwise["Sig_Wilcoxon_05"] = pairwise["Wilcoxon_MSE_Holm_p"] < alpha
    pairwise["Sig_DM_05"] = pairwise["DM_Holm_p"] < alpha

    # Aggregated summary per (Axis, Baseline, Variant, Label)
    agg_rows: list[dict] = []
    for (axis, baseline, variant, label), grp in pairwise.groupby(
        ["Axis", "Baseline", "Variant", "Label"], sort=False
    ):
        n_tasks = len(grp)
        improved = int((grp["Delta_MSE"] < 0).sum())
        degraded = int((grp["Delta_MSE"] > 0).sum())
        sig_w_improved = int(((grp["Delta_MSE"] < 0) & grp["Sig_Wilcoxon_05"]).sum())
        sig_w_degraded = int(((grp["Delta_MSE"] > 0) & grp["Sig_Wilcoxon_05"]).sum())
        sig_dm_improved = int(((grp["Delta_MSE"] < 0) & grp["Sig_DM_05"]).sum())
        sig_dm_degraded = int(((grp["Delta_MSE"] > 0) & grp["Sig_DM_05"]).sum())
        agg_rows.append(
            {
                "Axis": axis,
                "Label": label,
                "Baseline": baseline,
                "Variant": variant,
                "Num_Tasks": n_tasks,
                "Mean_Delta_MSE": float(grp["Delta_MSE"].mean()),
                "Mean_Pct_Delta_MSE": float(grp["Pct_Delta_MSE"].mean()),
                "Median_Pct_Delta_MSE": float(grp["Pct_Delta_MSE"].median()),
                "Mean_Delta_MAE": float(grp["Delta_MAE"].mean()),
                "Mean_Pct_Delta_MAE": float(grp["Pct_Delta_MAE"].mean()),
                "Median_Fit_Time_Ratio": float(grp["Fit_Time_Ratio"].median()),
                "Median_Total_Time_Ratio": float(grp["Total_Time_Ratio"].median()),
                "Tasks_Improved": improved,
                "Tasks_Degraded": degraded,
                "Sig_Wilcoxon_Improved": sig_w_improved,
                "Sig_Wilcoxon_Degraded": sig_w_degraded,
                "Sig_DM_Improved": sig_dm_improved,
                "Sig_DM_Degraded": sig_dm_degraded,
            }
        )

    axis_summary = pd.DataFrame(agg_rows)
    return pairwise, axis_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", type=Path, default=Path("results/metrics/ablation"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/metrics/ablation/statistical_analysis"),
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    summary_df = pd.read_csv(args.ablation_dir / "ablation_results.csv")
    windows_df = pd.read_csv(
        args.ablation_dir / "ablation_window_metrics.csv",
        parse_dates=["Cutoff_ds"],
    )

    pairwise, axis_summary = analyze_ablation(summary_df, windows_df, alpha=args.alpha)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairwise_path = args.output_dir / "ablation_pairwise_tests.csv"
    summary_path = args.output_dir / "ablation_axis_summary.csv"
    pairwise.to_csv(pairwise_path, index=False)
    axis_summary.to_csv(summary_path, index=False)

    print(f"Saved {len(pairwise)} paired tests to: {pairwise_path}")
    print(f"Saved {len(axis_summary)} axis summaries to: {summary_path}")
    if not axis_summary.empty:
        cols = [
            "Axis",
            "Variant",
            "Baseline",
            "Num_Tasks",
            "Mean_Pct_Delta_MSE",
            "Mean_Pct_Delta_MAE",
            "Median_Fit_Time_Ratio",
            "Sig_Wilcoxon_Improved",
            "Sig_Wilcoxon_Degraded",
            "Sig_DM_Improved",
            "Sig_DM_Degraded",
        ]
        print("\n" + axis_summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
