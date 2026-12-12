"""Ablation study model registry and factory (Issue #17).

Defines the four ablation axes and builds NeuralForecast models from
``configs/best_params.yaml`` with controlled single-factor overrides:

1. ``linear_decomposition``: DLinear (ma=25 baseline) vs ma in {1, 13, 49} and NLinear
2. ``patchtst_components``: PatchTST baseline vs RevIN off, patch_len/stride, encoder_layers
3. ``itransformer_variates``: iTransformer univariate (n_series=1) vs multivariate (all cols, with/without norm)
4. ``lookback_window``: DLinear, NLinear, PatchTST, iTransformer across L in {96, 192, 336, 512}
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from neuralforecast.models import DLinear, NLinear, PatchTST, iTransformer

from ts_forecasting_benchmark.models.neural import load_best_params

ABLATION_AXES = (
    "linear_decomposition",
    "patchtst_components",
    "itransformer_variates",
    "lookback_window",
)

MODEL_CLASSES: dict[str, type[Any]] = {
    "DLinear": DLinear,
    "NLinear": NLinear,
    "PatchTST": PatchTST,
    "iTransformer": iTransformer,
}

TUNED_SOURCE_MODEL: dict[str, str] = {
    "DLinear": "DLinear",
    "NLinear": "DLinear",
    "PatchTST": "PatchTST",
    "iTransformer": "iTransformer",
}

NLINEAR_DISALLOWED_PARAMS = {"moving_avg_window"}
RESERVED_TUNED_PARAMS = {"h", "max_steps", "random_seed", "accelerator", "devices", "n_series"}


@dataclass(frozen=True)
class AblationSpec:
    """Specification for one unique ablation model configuration."""

    variant_id: str
    axes: tuple[str, ...]
    base_model: str
    paradigm: str
    overrides: dict[str, Any] = field(default_factory=dict)
    multivariate: bool = False
    exclude_datasets: tuple[str, ...] = ()
    description: str = ""

    @property
    def axes_str(self) -> str:
        return "|".join(self.axes)

    @property
    def overrides_json(self) -> str:
        return json.dumps(self.overrides, sort_keys=True)


@dataclass(frozen=True)
class AblationComparison:
    """Paired statistical comparison between a baseline and an ablated variant."""

    axis: str
    baseline: str
    variant: str
    label: str


def _build_all_specs() -> list[AblationSpec]:
    specs: list[AblationSpec] = [
        # --- Axis 1: Linear Decomposition & Normalization (+ L=192 baselines for Axis 4) ---
        AblationSpec(
            variant_id="DLinear_base",
            axes=("linear_decomposition", "lookback_window"),
            base_model="DLinear",
            paradigm="Deep Learning (MLP / Linear)",
            overrides={"input_size": 192, "moving_avg_window": 25},
            description="Baseline tuned DLinear (L=192, MA=25)",
        ),
        AblationSpec(
            variant_id="DLinear_ma1",
            axes=("linear_decomposition",),
            base_model="DLinear",
            paradigm="Deep Learning (MLP / Linear)",
            overrides={"input_size": 192, "moving_avg_window": 1},
            description="DLinear with MA=1 (pure linear projection, no decomposition)",
        ),
        AblationSpec(
            variant_id="DLinear_ma13",
            axes=("linear_decomposition",),
            base_model="DLinear",
            paradigm="Deep Learning (MLP / Linear)",
            overrides={"input_size": 192, "moving_avg_window": 13},
            description="DLinear with shorter moving average window (MA=13)",
        ),
        AblationSpec(
            variant_id="DLinear_ma49",
            axes=("linear_decomposition",),
            base_model="DLinear",
            paradigm="Deep Learning (MLP / Linear)",
            overrides={"input_size": 192, "moving_avg_window": 49},
            description="DLinear with longer moving average window (MA=49)",
        ),
        AblationSpec(
            variant_id="NLinear_base",
            axes=("linear_decomposition", "lookback_window"),
            base_model="NLinear",
            paradigm="Deep Learning (MLP / Linear)",
            overrides={"input_size": 192},
            description="NLinear (last-value subtraction, L=192, DLinear lr/bs)",
        ),
        # --- Axis 2: PatchTST Components (+ L=192 baseline for Axis 4) ---
        AblationSpec(
            variant_id="PatchTST_base",
            axes=("patchtst_components", "lookback_window"),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": True,
                "patch_len": 16,
                "stride": 8,
                "encoder_layers": 3,
            },
            description="Baseline tuned PatchTST (L=192, RevIN=True, patch=16/8, layers=3)",
        ),
        AblationSpec(
            variant_id="PatchTST_no_revin",
            axes=("patchtst_components",),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": False,
                "patch_len": 16,
                "stride": 8,
                "encoder_layers": 3,
            },
            description="PatchTST without RevIN (revin=False)",
        ),
        AblationSpec(
            variant_id="PatchTST_no_patch",
            axes=("patchtst_components",),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": True,
                "patch_len": 1,
                "stride": 1,
                "encoder_layers": 3,
            },
            description="PatchTST without patching (point-wise tokens: patch_len=1, stride=1)",
        ),
        AblationSpec(
            variant_id="PatchTST_patch8",
            axes=("patchtst_components",),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": True,
                "patch_len": 8,
                "stride": 4,
                "encoder_layers": 3,
            },
            description="PatchTST with finer patches (patch_len=8, stride=4)",
        ),
        AblationSpec(
            variant_id="PatchTST_patch32",
            axes=("patchtst_components",),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": True,
                "patch_len": 32,
                "stride": 16,
                "encoder_layers": 3,
            },
            description="PatchTST with coarser patches (patch_len=32, stride=16)",
        ),
        AblationSpec(
            variant_id="PatchTST_layers0",
            axes=("patchtst_components",),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": True,
                "patch_len": 16,
                "stride": 8,
                "encoder_layers": 0,
            },
            description="PatchTST with 0 attention layers (RevIN + patching + linear head only)",
        ),
        AblationSpec(
            variant_id="PatchTST_layers1",
            axes=("patchtst_components",),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": True,
                "patch_len": 16,
                "stride": 8,
                "encoder_layers": 1,
            },
            description="PatchTST with 1 encoder attention layer",
        ),
        AblationSpec(
            variant_id="PatchTST_layers2",
            axes=("patchtst_components",),
            base_model="PatchTST",
            paradigm="Deep Learning (Attention)",
            overrides={
                "input_size": 192,
                "revin": True,
                "patch_len": 16,
                "stride": 8,
                "encoder_layers": 2,
            },
            description="PatchTST with 2 encoder attention layers",
        ),
        # --- Axis 3: iTransformer Univariate vs Multivariate (+ L=192 baseline for Axis 4) ---
        AblationSpec(
            variant_id="iTransformer_uni",
            axes=("itransformer_variates", "lookback_window"),
            base_model="iTransformer",
            paradigm="Deep Learning (Attention)",
            overrides={"input_size": 192, "use_norm": True},
            multivariate=False,
            description="Baseline univariate iTransformer (n_series=1, OT only, L=192)",
        ),
        AblationSpec(
            variant_id="iTransformer_multi",
            axes=("itransformer_variates",),
            base_model="iTransformer",
            paradigm="Deep Learning (Attention)",
            overrides={"input_size": 192, "use_norm": True},
            multivariate=True,
            exclude_datasets=("Electricity",),
            description="Multivariate iTransformer (all dataset variates, use_norm=True, eval on OT)",
        ),
        AblationSpec(
            variant_id="iTransformer_multi_no_norm",
            axes=("itransformer_variates",),
            base_model="iTransformer",
            paradigm="Deep Learning (Attention)",
            overrides={"input_size": 192, "use_norm": False},
            multivariate=True,
            exclude_datasets=("Electricity",),
            description="Multivariate iTransformer without instance norm (use_norm=False, eval on OT)",
        ),
    ]

    # --- Axis 4: Lookback Window Scaling L in {96, 336, 512} (L=192 reused from baselines) ---
    lookback_models = [
        ("DLinear", "Deep Learning (MLP / Linear)", {"moving_avg_window": 25}),
        ("NLinear", "Deep Learning (MLP / Linear)", {}),
        (
            "PatchTST",
            "Deep Learning (Attention)",
            {"revin": True, "patch_len": 16, "stride": 8, "encoder_layers": 3},
        ),
        ("iTransformer", "Deep Learning (Attention)", {"use_norm": True}),
    ]
    for model_name, paradigm, fixed_overrides in lookback_models:
        for lookback in (96, 336, 512):
            overrides = dict(fixed_overrides)
            overrides["input_size"] = lookback
            specs.append(
                AblationSpec(
                    variant_id=f"{model_name}_L{lookback}",
                    axes=("lookback_window",),
                    base_model=model_name,
                    paradigm=paradigm,
                    overrides=overrides,
                    multivariate=False,
                    description=f"{model_name} with lookback L={lookback}",
                )
            )

    return specs


ALL_ABLATION_SPECS: tuple[AblationSpec, ...] = tuple(_build_all_specs())
SPEC_BY_ID: dict[str, AblationSpec] = {s.variant_id: s for s in ALL_ABLATION_SPECS}

# Explicit paired comparisons for statistical significance testing (Baseline vs Variant).
# Negative Delta_MSE = Variant improves upon Baseline; Positive Delta_MSE = Variant degrades.
ABLATION_COMPARISONS: tuple[AblationComparison, ...] = (
    # Axis 1: Linear Decomposition
    AblationComparison("linear_decomposition", "DLinear_base", "DLinear_ma1", "Pure Linear (MA=1) vs DLinear (MA=25)"),
    AblationComparison("linear_decomposition", "DLinear_base", "DLinear_ma13", "DLinear (MA=13) vs DLinear (MA=25)"),
    AblationComparison("linear_decomposition", "DLinear_base", "DLinear_ma49", "DLinear (MA=49) vs DLinear (MA=25)"),
    AblationComparison("linear_decomposition", "DLinear_base", "NLinear_base", "NLinear vs DLinear (MA=25)"),
    AblationComparison("linear_decomposition", "DLinear_ma1", "NLinear_base", "NLinear vs Pure Linear (MA=1)"),
    # Axis 2: PatchTST Components
    AblationComparison("patchtst_components", "PatchTST_base", "PatchTST_no_revin", "No RevIN vs PatchTST base"),
    AblationComparison("patchtst_components", "PatchTST_base", "PatchTST_no_patch", "No Patching (p=1,s=1) vs PatchTST base"),
    AblationComparison("patchtst_components", "PatchTST_base", "PatchTST_patch8", "Patch 8/4 vs PatchTST base (16/8)"),
    AblationComparison("patchtst_components", "PatchTST_base", "PatchTST_patch32", "Patch 32/16 vs PatchTST base (16/8)"),
    AblationComparison("patchtst_components", "PatchTST_base", "PatchTST_layers0", "0 Attention Layers vs PatchTST base (3 layers)"),
    AblationComparison("patchtst_components", "PatchTST_base", "PatchTST_layers1", "1 Attention Layer vs PatchTST base (3 layers)"),
    AblationComparison("patchtst_components", "PatchTST_base", "PatchTST_layers2", "2 Attention Layers vs PatchTST base (3 layers)"),
    # Axis 3: iTransformer Variates
    AblationComparison("itransformer_variates", "iTransformer_uni", "iTransformer_multi", "Multivariate vs Univariate iTransformer"),
    AblationComparison("itransformer_variates", "iTransformer_uni", "iTransformer_multi_no_norm", "Multivariate (no norm) vs Univariate iTransformer"),
    AblationComparison("itransformer_variates", "iTransformer_multi", "iTransformer_multi_no_norm", "Multivariate (no norm) vs Multivariate (with norm)"),
    # Axis 4: Lookback Window Scaling (each L vs L=96 shortest context)
    AblationComparison("lookback_window", "DLinear_L96", "DLinear_base", "DLinear L=192 vs L=96"),
    AblationComparison("lookback_window", "DLinear_L96", "DLinear_L336", "DLinear L=336 vs L=96"),
    AblationComparison("lookback_window", "DLinear_L96", "DLinear_L512", "DLinear L=512 vs L=96"),
    AblationComparison("lookback_window", "NLinear_L96", "NLinear_base", "NLinear L=192 vs L=96"),
    AblationComparison("lookback_window", "NLinear_L96", "NLinear_L336", "NLinear L=336 vs L=96"),
    AblationComparison("lookback_window", "NLinear_L96", "NLinear_L512", "NLinear L=512 vs L=96"),
    AblationComparison("lookback_window", "PatchTST_L96", "PatchTST_base", "PatchTST L=192 vs L=96"),
    AblationComparison("lookback_window", "PatchTST_L96", "PatchTST_L336", "PatchTST L=336 vs L=96"),
    AblationComparison("lookback_window", "PatchTST_L96", "PatchTST_L512", "PatchTST L=512 vs L=96"),
    AblationComparison("lookback_window", "iTransformer_L96", "iTransformer_uni", "iTransformer L=192 vs L=96"),
    AblationComparison("lookback_window", "iTransformer_L96", "iTransformer_L336", "iTransformer L=336 vs L=96"),
    AblationComparison("lookback_window", "iTransformer_L96", "iTransformer_L512", "iTransformer L=512 vs L=96"),
)


def get_ablation_specs(
    axes: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
    dataset: str | None = None,
) -> list[AblationSpec]:
    """Return ordered, deduplicated ablation specs filtered by axes, variants, and dataset."""
    axes_set = set(axes) if axes is not None else None
    variants_set = {v.lower() for v in variants} if variants is not None else None

    selected: list[AblationSpec] = []
    for spec in ALL_ABLATION_SPECS:
        if axes_set is not None and not (axes_set & set(spec.axes)):
            continue
        if variants_set is not None and spec.variant_id.lower() not in variants_set:
            continue
        if dataset is not None and any(
            ex.lower() == dataset.lower() for ex in spec.exclude_datasets
        ):
            continue
        selected.append(spec)
    return selected


def build_ablation_model(
    spec: AblationSpec,
    h: int,
    max_steps: int = 200,
    n_series: int = 1,
    accelerator: str = "cpu",
    best_params_path: str | None = None,
    tuned_by_model: dict[str, dict[str, Any]] | None = None,
    seed: int = 42,
    quiet: bool = True,
) -> Any:
    """Instantiate a single NeuralForecast model matching an AblationSpec."""
    if tuned_by_model is None:
        tuned_by_model = load_best_params(best_params_path)

    cls = MODEL_CLASSES[spec.base_model]
    source_key = TUNED_SOURCE_MODEL[spec.base_model]
    tuned = tuned_by_model.get(source_key, {})

    params: dict[str, Any] = {
        "h": h,
        "input_size": 192,
        "max_steps": max_steps,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "random_seed": seed,
        "accelerator": accelerator,
        "devices": 1,
    }

    for k, v in tuned.items():
        if k in RESERVED_TUNED_PARAMS:
            continue
        if spec.base_model == "NLinear" and k in NLINEAR_DISALLOWED_PARAMS:
            continue
        params[k] = v

    # Apply explicit ablation overrides
    params.update(spec.overrides)

    if spec.base_model == "iTransformer":
        params["n_series"] = n_series

    params["alias"] = spec.variant_id

    if quiet:
        params.update(
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )

    return cls(**params)
