#!/usr/bin/env python3
"""Generate publication-quality visualizations for the Ablation Study (Issue #17).

Reads:
- results/metrics/ablation/ablation_results.csv
- results/metrics/ablation/statistical_analysis/ablation_pairwise_tests.csv
- results/metrics/ablation/statistical_analysis/ablation_axis_summary.csv

Saves figures to results/figures/ablation/:
1. ablation_component_deltas.png: %ΔMSE, %ΔMAE, and Fit-Time Ratio across Axes 1-3
2. ablation_patchtst_breakdown.png: PatchTST RevIN / Patching / Encoder Depth deep dive
3. ablation_lookback_scaling.png: Lookback window L in {96, 192, 336, 512} scaling curves
4. ablation_itransformer_variates.png: iTransformer Univariate vs Multivariate (+ use_norm)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

DATASET_ORDER = ["ETTh1", "ETTm1", "Weather", "Electricity"]
LOOKBACK_VALUES = [96, 192, 336, 512]

MODEL_COLORS = {
    "DLinear": "#1f77b4",
    "NLinear": "#17becf",
    "PatchTST": "#d62728",
    "iTransformer": "#9467bd",
}


def plot_component_deltas(axis_summary: pd.DataFrame, out_path: Path) -> None:
    """Plot mean/median %ΔMSE, %ΔMAE, and Fit Time Ratio for architectural ablations (Axes 1-3)."""
    focus_rows = [
        ("linear_decomposition", "DLinear_base", "DLinear_ma1", "DLinear: MA=1 (Pure Linear)"),
        ("linear_decomposition", "DLinear_base", "DLinear_ma13", "DLinear: MA=13"),
        ("linear_decomposition", "DLinear_base", "DLinear_ma49", "DLinear: MA=49"),
        ("linear_decomposition", "DLinear_base", "NLinear_base", "NLinear vs DLinear"),
        ("patchtst_components", "PatchTST_base", "PatchTST_no_revin", "PatchTST: No RevIN"),
        ("patchtst_components", "PatchTST_base", "PatchTST_no_patch", "PatchTST: No Patch (p=1)"),
        ("patchtst_components", "PatchTST_base", "PatchTST_patch8", "PatchTST: Patch 8/4"),
        ("patchtst_components", "PatchTST_base", "PatchTST_patch32", "PatchTST: Patch 32/16"),
        ("patchtst_components", "PatchTST_base", "PatchTST_layers0", "PatchTST: 0 Attn Layers"),
        ("patchtst_components", "PatchTST_base", "PatchTST_layers1", "PatchTST: 1 Attn Layer"),
        ("patchtst_components", "PatchTST_base", "PatchTST_layers2", "PatchTST: 2 Attn Layers"),
        (
            "itransformer_variates",
            "iTransformer_uni",
            "iTransformer_multi",
            "iTransformer: Multivariate",
        ),
        (
            "itransformer_variates",
            "iTransformer_uni",
            "iTransformer_multi_no_norm",
            "iTransformer: Multi (No Norm)",
        ),
    ]

    records = []
    for axis, base, var, short_label in focus_rows:
        sub = axis_summary[
            (axis_summary["Axis"] == axis)
            & (axis_summary["Baseline"] == base)
            & (axis_summary["Variant"] == var)
        ]
        if sub.empty:
            continue
        r = sub.iloc[0]
        records.append(
            {
                "Label": short_label,
                "Axis": axis,
                "Mean_Pct_MSE": float(r["Mean_Pct_Delta_MSE"]),
                "Median_Pct_MSE": float(r["Median_Pct_Delta_MSE"]),
                "Mean_Pct_MAE": float(r["Mean_Pct_Delta_MAE"]),
                "Fit_Ratio": float(r["Median_Fit_Time_Ratio"]),
                "Sig_W_Deg": int(r["Sig_Wilcoxon_Degraded"]),
                "Sig_W_Imp": int(r["Sig_Wilcoxon_Improved"]),
                "Num_Tasks": int(r["Num_Tasks"]),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return

    y_pos = np.arange(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.8), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.3, 1.0]})

    # Panel 1: Mean %ΔMSE (clipped visually if extreme outlier, annotated with exact value)
    ax0 = axes[0]
    mse_vals = df["Mean_Pct_MSE"].to_numpy()
    mse_clip = np.clip(mse_vals, -60, 120)
    colors_mse = ["#2ca02c" if v < 0 else "#d62728" for v in mse_vals]
    ax0.barh(y_pos, mse_clip, color=colors_mse, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax0.axvline(0.0, color="black", linewidth=1.0)
    for i, (val, clip_v, imp, deg) in enumerate(
        zip(mse_vals, mse_clip, df["Sig_W_Imp"], df["Sig_W_Deg"], strict=True)
    ):
        sig_note = f" (W:{imp}↓/{deg}↑)"
        ha = "left" if clip_v >= 0 else "right"
        offset = 2.0 if clip_v >= 0 else -2.0
        ax0.text(clip_v + offset, i, f"{val:+.1f}%{sig_note}", va="center", ha=ha, fontsize=8.5)
    ax0.set_xlim(-82, 200)
    ax0.set_xlabel("Średnia zmiana MSE vs Baseline (%)\n(ujemne = poprawa, dodatnie = pogorszenie)")
    ax0.set_title("Wpływ na MSE (%ΔMSE)")

    # Panel 2: Mean %ΔMAE
    ax1 = axes[1]
    mae_vals = df["Mean_Pct_MAE"].to_numpy()
    mae_clip = np.clip(mae_vals, -40, 80)
    colors_mae = ["#2ca02c" if v < 0 else "#ff7f0e" for v in mae_vals]
    ax1.barh(y_pos, mae_clip, color=colors_mae, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax1.axvline(0.0, color="black", linewidth=1.0)
    for i, (val, clip_v) in enumerate(zip(mae_vals, mae_clip, strict=True)):
        ha = "left" if clip_v >= 0 else "right"
        offset = 1.8 if clip_v >= 0 else -1.8
        ax1.text(clip_v + offset, i, f"{val:+.1f}%", va="center", ha=ha, fontsize=8.5)
    ax1.set_xlim(-35, 108)
    ax1.set_xlabel("Średnia zmiana MAE vs Baseline (%)\n(ujemne = poprawa, dodatnie = pogorszenie)")
    ax1.set_title("Wpływ na MAE (%ΔMAE)")

    # Panel 3: Median Fit Time Ratio
    ax2 = axes[2]
    ratios = df["Fit_Ratio"].to_numpy()
    colors_t = ["#1f77b4" if r <= 1.05 else "#9467bd" for r in ratios]
    ax2.barh(y_pos, ratios, color=colors_t, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax2.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
    max_r = max(float(np.nanmax(ratios)), 1.5)
    for i, val in enumerate(ratios):
        ax2.text(
            val + max_r * 0.025,
            i,
            f"{val:.2f}×",
            va="center",
            ha="left",
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
        )
    ax2.set_xlim(0, max_r * 1.25)
    ax2.set_xlabel("Mediana stosunku czasu treningu\n(Fit_Time_Variant / Baseline)")
    ax2.set_title("Koszt treningu (× Baseline)")

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(df["Label"])
    ax0.invert_yaxis()

    # Horizontal group separators between axes
    axis_changes = np.where(df["Axis"].to_numpy()[:-1] != df["Axis"].to_numpy()[1:])[0]
    for sep in axis_changes:
        for ax in axes:
            ax.axhline(sep + 0.5, color="gray", linestyle=":", linewidth=1.1)

    fig.suptitle(
        "Badanie Ablacyjne (Osie 1–3): Wpływ Komponentów na Błąd i Czas Treningu\n"
        "(W: liczba zadań z istotną poprawą ↓ / pogorszeniem ↑ wg Wilcoxona z korektą Holma, α=0.05)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_patchtst_breakdown(
    summary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Deep-dive plot on PatchTST: (1) Per-dataset %ΔMSE heatmap; (2) Accuracy vs Fit Time."""
    p_pair = pairwise_df[
        (pairwise_df["Axis"] == "patchtst_components")
        & (pairwise_df["Baseline"] == "PatchTST_base")
    ].copy()
    if p_pair.empty:
        return

    variant_order = [
        "PatchTST_no_revin",
        "PatchTST_no_patch",
        "PatchTST_patch8",
        "PatchTST_patch32",
        "PatchTST_layers0",
        "PatchTST_layers1",
        "PatchTST_layers2",
    ]
    pretty_names = {
        "PatchTST_no_revin": "No RevIN",
        "PatchTST_no_patch": "No Patching (p=1,s=1)",
        "PatchTST_patch8": "Patch 8/4",
        "PatchTST_patch32": "Patch 32/16",
        "PatchTST_layers0": "0 Attention Layers",
        "PatchTST_layers1": "1 Attention Layer",
        "PatchTST_layers2": "2 Attention Layers",
        "PatchTST_base": "PatchTST Base (3L, RevIN, p=16)",
    }

    p_pair["Task"] = p_pair["Dataset"] + "\nH=" + p_pair["Horizon"].astype(str)
    task_order = [
        f"{ds}\nH={h}"
        for ds in DATASET_ORDER
        for h in sorted(p_pair["Horizon"].unique())
        if f"{ds}\nH={h}" in p_pair["Task"].values
    ]
    present_variants = [v for v in variant_order if v in p_pair["Variant"].values]

    mat = p_pair.pivot(index="Variant", columns="Task", values="Pct_Delta_MSE").reindex(
        index=present_variants, columns=task_order
    )
    sig_w = p_pair.pivot(index="Variant", columns="Task", values="Sig_Wilcoxon_05").reindex(
        index=present_variants, columns=task_order
    )

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Heatmap of %ΔMSE clipped to [-40, +100] for visual contrast
    clipped = np.clip(mat.to_numpy(dtype=float), -40, 100)
    im = ax0.imshow(clipped, cmap="RdYlGn_r", vmin=-40, vmax=100, aspect="auto")
    ax0.set_xticks(np.arange(len(task_order)))
    ax0.set_xticklabels(task_order, fontsize=9)
    ax0.set_yticks(np.arange(len(present_variants)))
    ax0.set_yticklabels([pretty_names[v] for v in present_variants], fontsize=9.5)
    ax0.grid(False)
    ax0.set_title("PatchTST: %ΔMSE vs Baseline na każdym zadaniu (* = Wilcoxon Holm p<0.05)")

    for i in range(len(present_variants)):
        for j in range(len(task_order)):
            val = mat.iloc[i, j]
            is_sig = bool(sig_w.iloc[i, j]) if pd.notna(sig_w.iloc[i, j]) else False
            if pd.isna(val):
                continue
            star = "*" if is_sig else ""
            txt_color = "white" if (val > 65 or val < -25) else "black"
            ax0.text(j, i, f"{val:+.1f}%{star}", ha="center", va="center", color=txt_color, fontsize=8.3, fontweight="bold" if is_sig else "normal")

    cbar = fig.colorbar(im, ax=ax0, fraction=0.035, pad=0.03)
    cbar.set_label("%ΔMSE (kolor przycięty do [-40%, +100%])")

    # Right panel: Fit Time vs Mean %ΔMSE scatter (zoomed on main cluster; No RevIN callout at top)
    p_sum = summary_df[summary_df["Variant"].isin(["PatchTST_base", *present_variants])]
    fit_by_var = p_sum.groupby("Variant")["Fit_Time_s"].mean()
    pct_by_var = p_pair.groupby("Variant")["Pct_Delta_MSE"].mean()
    pct_by_var["PatchTST_base"] = 0.0

    label_offsets = {
        "PatchTST_layers0": (-6, 20),
        "PatchTST_layers1": (-48, -32),
        "PatchTST_patch32": (12, 16),
        "PatchTST_layers2": (12, 26),
        "PatchTST_base": (14, 20),
        "PatchTST_patch8": (12, -16),
        "PatchTST_no_patch": (-110, 18),
    }

    for var in ["PatchTST_base", *present_variants]:
        if var not in fit_by_var.index or var == "PatchTST_no_revin":
            continue
        x = float(fit_by_var[var])
        y = float(pct_by_var[var])
        is_base = var == "PatchTST_base"
        color = "#1f77b4" if is_base else ("#2ca02c" if var == "PatchTST_layers0" else "#ff7f0e")
        marker = "*" if is_base else "o"
        size = 240 if is_base else 100
        ax1.scatter(x, y, s=size, color=color, marker=marker, edgecolor="black", zorder=5)
        dx, dy = label_offsets.get(var, (8, 8))
        ax1.annotate(
            f"{pretty_names[var]}\n({y:+.1f}%, {x:.1f}s)",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.75},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.0},
        )

    if "PatchTST_no_revin" in fit_by_var.index:
        x_nr = float(fit_by_var["PatchTST_no_revin"])
        y_nr = float(pct_by_var["PatchTST_no_revin"])
        ax1.annotate(
            f"↑ No RevIN (poza skalą): {y_nr:+.1f}% MSE ({x_nr:.1f}s)",
            xy=(x_nr, 6.9),
            xytext=(x_nr * 1.15, 6.2),
            fontsize=8.8,
            fontweight="bold",
            color="#b22222",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fdecea", "edgecolor": "#d62728"},
            arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.3},
        )

    ax1.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax1.set_xscale("log")
    ax1.set_xticks([2, 3, 5, 10, 20, 45])
    ax1.xaxis.set_major_formatter(plt.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(1.5, 62)
    ax1.set_ylim(-3.2, 7.6)
    ax1.set_xlabel("Średni czas treningu Fit_Time_s (s) [skala log]")
    ax1.set_ylabel("Średnia zmiana MSE vs PatchTST Base (%)")
    ax1.set_title("PatchTST: Dokładność (%ΔMSE) vs Koszt Treningu")

    fig.suptitle("Ablacja Komponentów PatchTST: RevIN, Patching i Liczba Warstw Uwagi", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_lookback_scaling(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot MSE vs Lookback Window L in {96, 192, 336, 512} across all 4 datasets and 2 horizons."""
    lb_df = summary_df[summary_df["Axes"].str.contains("lookback_window", na=False)].copy()
    if lb_df.empty:
        return

    datasets = [ds for ds in DATASET_ORDER if ds in lb_df["Dataset"].unique()]
    horizons = sorted(lb_df["Horizon"].unique())
    n_rows = len(horizons)
    n_cols = len(datasets)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.1 * n_cols, 3.6 * n_rows), sharex=True)
    if n_rows == 1:
        axes = np.array([axes])
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    models = ["DLinear", "NLinear", "PatchTST", "iTransformer"]
    markers = {"DLinear": "o", "NLinear": "s", "PatchTST": "^", "iTransformer": "D"}

    for r_idx, h in enumerate(horizons):
        for c_idx, ds in enumerate(datasets):
            ax = axes[r_idx, c_idx]
            sub = lb_df[(lb_df["Dataset"] == ds) & (lb_df["Horizon"] == h)]
            for model in models:
                msub = sub[sub["Base_Model"] == model].sort_values("Input_Size")
                if msub.empty:
                    continue
                ax.plot(
                    msub["Input_Size"],
                    msub["MSE"],
                    marker=markers[model],
                    linewidth=2.0,
                    markersize=6,
                    color=MODEL_COLORS[model],
                    label=model,
                )
            ax.set_xticks(LOOKBACK_VALUES)
            ax.set_title(f"{ds} (H={h})", fontsize=10.5, fontweight="bold")
            if r_idx == n_rows - 1:
                ax.set_xlabel("Okno wejściowe $L$")
            if c_idx == 0:
                ax.set_ylabel("MSE (niżej = lepiej)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(models),
        frameon=True,
        bbox_to_anchor=(0.5, 0.945),
        fontsize=10,
    )
    fig.suptitle(
        "Skalowanie Okna Wejściowego ($L \\in \\{96, 192, 336, 512\\}$): Linear vs Transformer",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_itransformer_variates(
    summary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Compare iTransformer Univariate (n_series=1) vs Multivariate (with/without use_norm)."""
    it_df = summary_df[
        summary_df["Variant"].isin(["iTransformer_uni", "iTransformer_multi", "iTransformer_multi_no_norm"])
    ].copy()
    # Keep only datasets where multivariate was actually evaluated
    multi_ds = it_df.loc[it_df["Multivariate"], "Dataset"].unique()
    it_df = it_df[it_df["Dataset"].isin(multi_ds)].copy()
    if it_df.empty:
        return

    it_df["Task"] = it_df["Dataset"] + "\nH=" + it_df["Horizon"].astype(str)
    tasks = [
        f"{ds}\nH={h}"
        for ds in DATASET_ORDER
        if ds in multi_ds
        for h in sorted(it_df["Horizon"].unique())
    ]

    variants = ["iTransformer_uni", "iTransformer_multi", "iTransformer_multi_no_norm"]
    v_labels = {
        "iTransformer_uni": "Univariate (n_series=1, OT)",
        "iTransformer_multi": "Multivariate (all cols, norm=True)",
        "iTransformer_multi_no_norm": "Multivariate (all cols, norm=False)",
    }
    v_colors = {
        "iTransformer_uni": "#1f77b4",
        "iTransformer_multi": "#9467bd",
        "iTransformer_multi_no_norm": "#d62728",
    }

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel 1: Relative MSE (% change vs Univariate) across tasks
    x = np.arange(len(tasks))
    width = 0.34
    pair_it = pairwise_df[
        (pairwise_df["Axis"] == "itransformer_variates")
        & (pairwise_df["Baseline"] == "iTransformer_uni")
    ].copy()
    pair_it["Task"] = pair_it["Dataset"] + "\nH=" + pair_it["Horizon"].astype(str)

    for idx, var in enumerate(["iTransformer_multi", "iTransformer_multi_no_norm"]):
        sub = pair_it[pair_it["Variant"] == var].set_index("Task").reindex(tasks)
        vals = sub["Pct_Delta_MSE"].to_numpy(dtype=float)
        sigs = sub["Sig_Wilcoxon_05"].fillna(False).to_numpy(dtype=bool)
        offset = (idx - 0.5) * width
        bars = ax0.bar(x + offset, vals, width=width, color=v_colors[var], alpha=0.88, edgecolor="black", linewidth=0.5, label=v_labels[var])
        for b, val, is_sig in zip(bars, vals, sigs, strict=True):
            if np.isnan(val):
                continue
            star = "*" if is_sig else ""
            va = "bottom" if val >= 0 else "top"
            y_txt = val + (1.5 if val >= 0 else -1.5)
            ax0.text(b.get_x() + b.get_width() / 2, y_txt, f"{val:+.1f}%{star}", ha="center", va=va, fontsize=8.2, fontweight="bold" if is_sig else "normal")

    ax0.axhline(0.0, color="black", linewidth=1.0)
    ax0.set_ylim(-36, 288)
    ax0.set_xticks(x)
    ax0.set_xticklabels(tasks, fontsize=9)
    ax0.set_ylabel("%ΔMSE vs iTransformer Univariate (OT)\n(ujemne = zysk z wielozmienności)")
    ax0.set_title("Wpływ wielozmienności i normalizacji w iTransformer (* = Wilcoxon Holm p<0.05)")
    ax0.legend(loc="best", fontsize=8.8)

    # Panel 2: Total Time (Fit + Infer) across tasks
    width3 = 0.25
    for idx, var in enumerate(variants):
        sub = it_df[it_df["Variant"] == var].set_index("Task").reindex(tasks)
        times = sub["Time (s)"].to_numpy(dtype=float)
        offset = (idx - 1) * width3
        ax1.bar(x + offset, times, width=width3, color=v_colors[var], alpha=0.88, edgecolor="black", linewidth=0.5, label=v_labels[var])

    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=9)
    ax1.set_ylabel("Łączny czas treningu + inferencji (s)")
    ax1.set_title("Koszt obliczeniowy: Univariate vs Multivariate")
    ax1.legend(loc="best", fontsize=8.3)

    fig.suptitle(
        "Ablacja iTransformer: Tryb Jednowymiarowy (n_series=1) vs Wielozmienny (ETTh1/ETTm1: 7, Weather: 21 cech)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", type=Path, default=Path("results/metrics/ablation"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures/ablation"))
    args = parser.parse_args()

    summary_df = pd.read_csv(args.ablation_dir / "ablation_results.csv")
    pairwise_df = pd.read_csv(
        args.ablation_dir / "statistical_analysis/ablation_pairwise_tests.csv"
    )
    axis_summary = pd.read_csv(
        args.ablation_dir / "statistical_analysis/ablation_axis_summary.csv"
    )

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_component_deltas(axis_summary, args.figures_dir / "ablation_component_deltas.png")
    plot_patchtst_breakdown(
        summary_df, pairwise_df, args.figures_dir / "ablation_patchtst_breakdown.png"
    )
    plot_lookback_scaling(summary_df, args.figures_dir / "ablation_lookback_scaling.png")
    plot_itransformer_variates(
        summary_df, pairwise_df, args.figures_dir / "ablation_itransformer_variates.png"
    )

    print(f"Saved ablation figures to: {args.figures_dir}/")


if __name__ == "__main__":
    main()
