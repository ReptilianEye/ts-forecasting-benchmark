"""Report paired tests and diagnostics for the rolling benchmark."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ts_forecasting_benchmark.data import SPLIT_CONFIGS
from ts_forecasting_benchmark.evaluation import friedman_nemenyi_test, wilcoxon_test
from ts_forecasting_benchmark.evaluation.statistical_tests import diebold_mariano_window_test

KEY = ["Window_Idx", "Cutoff_ds"]


def serial_diagnostics(values):
    """Lag-one autocorrelation and Ljung–Box p-value up to five lags."""
    centered = np.asarray(values, dtype=float) - np.mean(values)
    n = len(centered)
    variance = centered @ centered
    if n < 8 or variance == 0:
        return np.nan, np.nan
    lags = np.arange(1, min(5, n // 4) + 1)
    acf = np.array([centered[lag:] @ centered[:-lag] / variance for lag in lags])
    q = n * (n + 2) * np.sum(acf**2 / (n - lags))
    return acf[0], stats.chi2.sf(q, len(lags))


def holm(pvalues):
    ordered = pvalues.dropna().sort_values()
    adjusted = ((len(ordered) - np.arange(len(ordered))) * ordered).cummax().clip(upper=1)
    return adjusted.reindex(pvalues.index)


def paired_results(windows, residual_dirs):
    pairs, diagnostics, task_scores = [], [], []
    for (dataset, horizon), group in windows.groupby(["Dataset", "Horizon"]):
        losses = group.pivot(index=KEY, columns="Model", values="MSE").sort_index(level="Cutoff_ds")
        if not np.isfinite(losses.to_numpy()).all():
            raise ValueError(f"{dataset} H={horizon}: missing or invalid paired window losses")
        cutoffs = losses.index.get_level_values("Cutoff_ds")
        if cutoffs.has_duplicates or losses.index.get_level_values("Window_Idx").has_duplicates:
            raise ValueError(f"{dataset} H={horizon}: mismatched window identifiers")
        freq = SPLIT_CONFIGS[dataset]["freq"]
        span = horizon * pd.Timedelta(pd.tseries.frequencies.to_offset(freq))
        gaps = cutoffs.to_series().diff().dropna()
        regular = gaps.nunique() <= 1
        overlap = bool((gaps < span).any())
        task_scores.append(losses.mean().rename((dataset, horizon)))
        terminal = pd.DataFrame()
        paths = [root / f"residuals_{dataset}_H{horizon}.csv" for root in residual_dirs]
        residuals = [
            pd.read_csv(path, usecols=["Window_Idx", "Model", "Step", "residual"])
            for path in paths
            if path.exists()
        ]
        if residuals:
            raw = pd.concat(residuals, ignore_index=True)
            terminal = (
                raw.loc[raw["Step"] == horizon]
                .pivot(index="Window_Idx", columns="Model", values="residual")
                .reindex(losses.index.get_level_values("Window_Idx"))
            )
        for model in losses:
            values = terminal[model] if model in terminal else pd.Series(dtype=float)
            available = len(values) == len(losses) and np.isfinite(values).all()
            acf, lb = serial_diagnostics(values) if available and regular else (np.nan, np.nan)
            diagnostics.append(
                (dataset, horizon, model, len(losses), overlap, regular, available, acf, lb)
            )
        for first, second in combinations(losses.columns, 2):
            x, y = losses[first].to_numpy(), losses[second].to_numpy()
            delta = x - y
            acf, lb = serial_diagnostics(delta) if regular else (np.nan, np.nan)
            dm = wilcoxon = {"statistic": np.nan, "pvalue": np.nan}
            status = "ok"
            if len(x) < 2:
                status = "insufficient windows"
            elif overlap or not regular:
                status = "overlapping or irregular windows"
            else:
                wilcoxon = wilcoxon_test(x, y)
                try:
                    dm = diebold_mariano_window_test(x, y, max_lag=min(5, len(x) // 4))
                except ValueError as exc:
                    status = str(exc)
            skew = (
                stats.skew(delta, bias=False) if len(delta) >= 3 and np.ptp(delta) > 0 else np.nan
            )
            pairs.append(
                (
                    dataset,
                    horizon,
                    first,
                    second,
                    len(x),
                    np.mean(delta),
                    acf,
                    lb,
                    skew,
                    dm["statistic"],
                    dm["pvalue"],
                    wilcoxon["statistic"],
                    wilcoxon["pvalue"],
                    status,
                )
            )
    pair_frame = pd.DataFrame(
        pairs,
        columns=[
            "Dataset",
            "Horizon",
            "Model_1",
            "Model_2",
            "Windows",
            "Delta_MSE",
            "Loss_ACF1",
            "Loss_Ljung_Box_p",
            "Loss_Difference_Skew",
            "DM",
            "DM_p",
            "Wilcoxon",
            "Wilcoxon_p",
            "Status",
        ],
    )
    for test in ("DM", "Wilcoxon"):
        pair_frame[f"{test}_Holm_p"] = holm(pair_frame[f"{test}_p"])
    residual_frame = pd.DataFrame(
        diagnostics,
        columns=[
            "Dataset",
            "Horizon",
            "Model",
            "Windows",
            "Overlap",
            "Regular",
            "Residuals_Available",
            "Residual_ACF1",
            "Residual_Ljung_Box_p",
        ],
    )
    scores = pd.DataFrame(task_scores)
    scores.index = pd.MultiIndex.from_tuples(scores.index, names=["Dataset", "Horizon"])
    return pair_frame, residual_frame, scores


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument(
        "--additional-metrics-dir", action="extend", nargs="+", type=Path, default=[]
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/metrics/statistical_analysis")
    )
    return parser.parse_args()


def load_window_metrics(roots):
    windows = pd.concat(
        [pd.read_csv(root / "window_metrics.csv", parse_dates=["Cutoff_ds"]) for root in roots],
        ignore_index=True,
    )
    dups = windows.duplicated(subset=["Dataset", "Horizon", "Model", "Window_Idx"])
    if dups.any():
        raise ValueError(
            "Duplicate (Dataset, Horizon, Model, Window_Idx) entries in window metrics"
        )
    return windows


def main():
    args = parse_args()
    roots = [args.metrics_dir, *args.additional_metrics_dir]
    windows = load_window_metrics(roots)
    pairs, diagnostics, scores = paired_results(windows, [root / "residuals" for root in roots])
    omnibus, ranks, posthoc = [], [], []
    for horizon, by_dataset in scores.groupby(level="Horizon"):
        # A dataset contributes at most one block to each omnibus test.
        result = friedman_nemenyi_test(by_dataset)
        omnibus.append((horizon, len(by_dataset), result["statistic"], result["pvalue"]))
        ranks.extend((horizon, model, rank) for model, rank in result["mean_ranks"].items())
        pvalues = result["nemenyi_pvalues"]
        posthoc.extend((horizon, a, b, pvalues.loc[a, b]) for a, b in combinations(pvalues, 2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output_dir / "pairwise.csv", index=False)
    diagnostics.to_csv(args.output_dir / "window_diagnostics.csv", index=False)
    for name, rows, columns in (
        ("ranks", ranks, ["Horizon", "Model", "Mean_Rank"]),
        ("nemenyi", posthoc, ["Horizon", "Model_1", "Model_2", "p"]),
    ):
        pd.DataFrame(rows, columns=columns).to_csv(args.output_dir / f"{name}.csv", index=False)
    friedman = pd.DataFrame(omnibus, columns=["Horizon", "Datasets", "Statistic", "p"])
    friedman["Holm_p"] = holm(friedman["p"])
    friedman.to_csv(args.output_dir / "friedman.csv", index=False)


if __name__ == "__main__":
    main()
