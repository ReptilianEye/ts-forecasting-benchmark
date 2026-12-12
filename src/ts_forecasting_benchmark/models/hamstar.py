"""HAMSTAR (NeurIPS 2026) model and training utilities.

Adapted from the official MIT-licensed implementation:
"HAMSTAR: Hamiltonian Structured Inter-Period Refinement for Long-Term Time Series Forecasting"
Authors: Jaeyo Chang, Seohyun Kim, Dong-Joon Lim (NeurIPS 2026)
Repository: https://github.com/HAMSTAR-NeurIPS/HAMSTAR
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ts_forecasting_benchmark.data import RollingWindow
from ts_forecasting_benchmark.utils import set_seed


@dataclass(frozen=True)
class HAMSTARConfig:
    """Configuration for HAMSTAR architecture and training."""

    seq_len: int = 720
    pred_len: int = 96
    enc_in: int = 1
    period_len: int = 24
    emb_num: int = 128
    e_layers: int = 2
    n_steps: int = 6
    dropout: float = 0.1
    use_revin: bool = True
    learning_rate: float = 1e-3
    batch_size: int = 256
    train_epochs: int = 30
    patience: int = 10


# Official per-(dataset, horizon) hyperparameters from HAMSTAR-NeurIPS/HAMSTAR/scripts/*.sh
_HAMSTAR_PRESETS: dict[tuple[str, int], dict[str, float | int]] = {
    # ETTh1 (period_len=24)
    ("etth1", 96): {"emb_num": 192, "e_layers": 1, "n_steps": 5, "dropout": 0.2, "learning_rate": 0.002},
    ("etth1", 192): {"emb_num": 256, "e_layers": 1, "n_steps": 7, "dropout": 0.01, "learning_rate": 0.001},
    ("etth1", 336): {"emb_num": 112, "e_layers": 1, "n_steps": 6, "dropout": 0.2, "learning_rate": 0.001},
    ("etth1", 720): {"emb_num": 112, "e_layers": 3, "n_steps": 7, "dropout": 0.2, "learning_rate": 0.01},
    # ETTm1 (period_len=96)
    ("ettm1", 96): {"emb_num": 256, "e_layers": 3, "n_steps": 6, "dropout": 0.01, "learning_rate": 0.005},
    ("ettm1", 192): {"emb_num": 128, "e_layers": 3, "n_steps": 5, "dropout": 0.1, "learning_rate": 0.005},
    ("ettm1", 336): {"emb_num": 128, "e_layers": 3, "n_steps": 4, "dropout": 0.1, "learning_rate": 0.001},
    ("ettm1", 720): {"emb_num": 128, "e_layers": 2, "n_steps": 4, "dropout": 0.01, "learning_rate": 0.0005},
    # Weather (period_len=144)
    ("weather", 96): {"emb_num": 240, "e_layers": 3, "n_steps": 4, "dropout": 0.15, "learning_rate": 0.005},
    ("weather", 192): {"emb_num": 80, "e_layers": 2, "n_steps": 7, "dropout": 0.01, "learning_rate": 0.005},
    ("weather", 336): {"emb_num": 256, "e_layers": 2, "n_steps": 6, "dropout": 0.01, "learning_rate": 0.01},
    ("weather", 720): {"emb_num": 16, "e_layers": 2, "n_steps": 6, "dropout": 0.1, "learning_rate": 0.01},
    # Electricity (period_len=24)
    ("electricity", 96): {"emb_num": 80, "e_layers": 2, "n_steps": 7, "dropout": 0.01, "learning_rate": 0.01},
    ("electricity", 192): {"emb_num": 160, "e_layers": 2, "n_steps": 7, "dropout": 0.01, "learning_rate": 0.01},
    ("electricity", 336): {"emb_num": 176, "e_layers": 2, "n_steps": 5, "dropout": 0.01, "learning_rate": 0.01},
    ("electricity", 720): {"emb_num": 176, "e_layers": 2, "n_steps": 5, "dropout": 0.01, "learning_rate": 0.01},
}


def get_hamstar_config(
    dataset: str,
    horizon: int,
    period_len: int,
    seq_len: int = 720,
    train_epochs: int = 30,
    patience: int = 10,
    batch_size: int = 256,
    enc_in: int = 1,
) -> HAMSTARConfig:
    """Resolve official HAMSTAR hyperparameters for a dataset and forecast horizon."""
    preset = _HAMSTAR_PRESETS.get((dataset.lower(), int(horizon)), {})
    emb_num = int(preset.get("emb_num", 128))
    if emb_num % 2 != 0:
        emb_num += 1
    return HAMSTARConfig(
        seq_len=seq_len,
        pred_len=int(horizon),
        enc_in=enc_in,
        period_len=int(period_len),
        emb_num=emb_num,
        e_layers=int(preset.get("e_layers", 2)),
        n_steps=int(preset.get("n_steps", 6)),
        dropout=float(preset.get("dropout", 0.1)),
        learning_rate=float(preset.get("learning_rate", 1e-3)),
        batch_size=batch_size,
        train_epochs=train_epochs,
        patience=patience,
    )


def _circular_pad_last(x: torch.Tensor, pad_len: int) -> torch.Tensor:
    """Right-pad the last dimension circularly using pure slicing (MPS-safe)."""
    if pad_len <= 0:
        return x
    length = x.shape[-1]
    if pad_len <= length:
        return torch.cat([x, x[..., :pad_len]], dim=-1)
    repeats = (pad_len // length) + 1
    repeated = x.repeat(*([1] * (x.ndim - 1)), repeats)
    return torch.cat([x, repeated[..., :pad_len]], dim=-1)


class RevIN(nn.Module):
    """Reversible Instance Normalization over the temporal axis."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        mean = x.mean(1, keepdim=True)
        std = (x.var(1, keepdim=True, unbiased=False) + self.eps).sqrt()
        x_norm = (x - mean) / std
        if self.affine:
            x_norm = x_norm * self.weight + self.bias
        return x_norm, (mean, std)

    def denormalize(self, y: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mean, std = stats
        return y * std + mean


class SqrtProjection(nn.Module):
    """Kronecker-factored linear projection for the low-frequency trend branch."""

    def __init__(self, in_size: int, out_size: int, bias: bool = False):
        super().__init__()
        self.sqrt_in = math.ceil(math.sqrt(in_size))
        self.sqrt_out = math.ceil(math.sqrt(out_size))
        self.pad_in = self.sqrt_in**2 - in_size
        self.out_size = out_size
        self.T1 = nn.Linear(self.sqrt_in, self.sqrt_out, bias=bias)
        self.T2 = nn.Linear(self.sqrt_in, self.sqrt_out, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prefix_shape = x.shape[:-1]
        if self.pad_in > 0:
            x = F.pad(x, (0, self.pad_in))
        x = x.reshape(*prefix_shape, self.sqrt_in, self.sqrt_in)
        x = self.T1(x).transpose(-1, -2)
        x = self.T2(x).transpose(-1, -2)
        return x.reshape(*prefix_shape, -1)[..., : self.out_size]


class HAMSTARBlock(nn.Module):
    """Inter-Period Coupled Dynamics Module with symplectic Stormer-Verlet updates."""

    def __init__(self, d_model: int, num_periods: int, n_steps: int = 3, dropout: float = 0.1):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("HAMSTARBlock requires an even d_model.")

        self.d_half = d_model // 2
        self.K = num_periods
        self.n_steps = n_steps

        self.log_eta = nn.Parameter(torch.tensor(-2.3))
        self.L_lower = nn.Parameter(torch.randn(num_periods, num_periods) * 0.01)
        self.L_diag_raw = nn.Parameter(torch.full((num_periods,), -2.3))
        self.u_raw = nn.Parameter(torch.randn(num_periods) * 0.01)
        self.v_adapt = nn.Linear(self.d_half, 1, bias=True)

        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _get_A_base(self) -> torch.Tensor:
        mask = torch.tril(
            torch.ones(self.K, self.K, device=self.L_lower.device, dtype=self.L_lower.dtype),
            diagonal=-1,
        )
        lower = self.L_lower * mask
        diag = F.softplus(self.L_diag_raw)
        L = lower + torch.diag(diag)
        return L @ L.t()

    def _build_transition(self, A_eff: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        batch_size = A_eff.shape[0]
        K = self.K
        eye = torch.eye(K, device=A_eff.device, dtype=A_eff.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        eta2 = eta**2

        M_qq = eye - (eta2 / 2) * A_eff
        M_qp = eta * eye
        M_pq = -eta * torch.bmm(A_eff, eye - (eta2 / 4) * A_eff)
        M_pp = eye - (eta2 / 2) * A_eff

        top = torch.cat([M_qq, M_qp], dim=-1)
        bottom = torch.cat([M_pq, M_pp], dim=-1)
        return torch.cat([top, bottom], dim=-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, K, _ = x.shape
        q = x[..., : self.d_half]
        p = x[..., self.d_half :]

        eta = F.softplus(self.log_eta).clamp(max=0.5)
        A_base = self._get_A_base()

        q_summary = q.mean(dim=1)
        alpha = F.softplus(self.v_adapt(q_summary)).view(batch_size, 1, 1)

        u = self.u_raw / (self.u_raw.norm() + 1e-6)
        u_col = u.view(1, K, 1)
        uu_t = torch.bmm(
            u_col.expand(batch_size, -1, -1),
            u_col.transpose(-1, -2).expand(batch_size, -1, -1),
        )
        A_eff = A_base.unsqueeze(0) + alpha * uu_t

        # Use direct symplectic loop on MPS (where matrix_power lacks native support) or large K
        if x.device.type == "mps" or K > 32 or batch_size * K * K > 20_000_000:
            for _ in range(self.n_steps):
                fq = torch.matmul(A_eff, q)
                p = p - (eta / 2) * fq
                q = q + eta * p
                fq = torch.matmul(A_eff, q)
                p = p - (eta / 2) * fq
        else:
            transition = self._build_transition(A_eff, eta)
            transition_n = torch.linalg.matrix_power(transition, self.n_steps)
            state = torch.cat([q, p], dim=1)
            state = torch.bmm(transition_n, state)
            q = state[:, :K, :]
            p = state[:, K:, :]

        y = torch.cat([q, p], dim=-1)
        y = self.proj(y)
        return self.norm(self.dropout(y) + x)


class HAMSTAR(nn.Module):
    """HAMSTAR: Hamiltonian Structured Inter-Period Refinement network."""

    def __init__(self, configs: HAMSTARConfig):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len

        latent = int(configs.emb_num)
        if latent % 2 != 0:
            latent += 1
        self.latent = latent

        self.e_layers = configs.e_layers
        self.dropout = configs.dropout
        self.n_steps = configs.n_steps

        self.num_periods_in = (self.seq_len + self.period_len - 1) // self.period_len
        self.num_periods_out = (self.pred_len + self.period_len - 1) // self.period_len

        self.use_revin = bool(configs.use_revin)
        if self.use_revin:
            self.revin = RevIN(self.enc_in)

        self.trend_proj = SqrtProjection(self.seq_len, self.pred_len)
        self.embed = nn.Linear(self.period_len, self.latent)
        self.pos_embed = nn.Parameter(
            torch.randn(1, 1, self.num_periods_in, self.latent) * 0.02
        )

        self.layers = nn.ModuleList(
            [
                HAMSTARBlock(
                    self.latent,
                    self.num_periods_in,
                    n_steps=self.n_steps,
                    dropout=self.dropout,
                )
                for _ in range(self.e_layers)
            ]
        )

        self.block_decoder = nn.Linear(self.num_periods_in, self.num_periods_out)
        self.predictor = nn.Linear(self.latent, self.period_len)
        self.channel_scale = nn.Parameter(torch.ones(self.enc_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, num_channels = x.shape

        if self.use_revin:
            x, stats = self.revin.normalize(x)
        else:
            stats = None

        x_trend = F.avg_pool1d(
            x.permute(0, 2, 1),
            kernel_size=self.period_len,
            stride=1,
            padding=self.period_len // 2,
        )
        if x_trend.shape[2] != seq_len:
            x_trend = x_trend[..., :seq_len]
        trend_pred = self.trend_proj(x_trend).permute(0, 2, 1)

        x_seasonal = x - x_trend.permute(0, 2, 1)
        x_channel_first = x_seasonal.permute(0, 2, 1)

        pad_len = self.num_periods_in * self.period_len - seq_len
        if pad_len > 0:
            x_channel_first = _circular_pad_last(x_channel_first, pad_len)

        x_periods = x_channel_first.view(
            batch_size,
            num_channels,
            self.num_periods_in,
            self.period_len,
        )

        z = self.embed(x_periods) + self.pos_embed
        z = z.view(batch_size * num_channels, self.num_periods_in, self.latent)

        for layer in self.layers:
            z = layer(z)

        z = z.transpose(1, 2)
        z = self.block_decoder(z).transpose(1, 2)

        y_seasonal = self.predictor(z)
        y_seasonal = y_seasonal.view(batch_size, num_channels, -1)
        y_seasonal = y_seasonal[:, :, : self.pred_len].permute(0, 2, 1)

        y_hat = y_seasonal * self.channel_scale.view(1, 1, -1) + trend_pred

        if self.use_revin:
            y_hat = self.revin.denormalize(y_hat, stats)

        return y_hat


class _SlidingWindowDataset(Dataset):
    """Univariate sliding-window dataset over a 1D numpy series."""

    def __init__(self, series: np.ndarray, seq_len: int, pred_len: int):
        self.series = np.asarray(series, dtype=np.float32)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.n_samples = max(0, len(self.series) - self.seq_len - self.pred_len + 1)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_end = idx + self.seq_len
        x = torch.from_numpy(self.series[idx:s_end]).unsqueeze(-1)
        y = torch.from_numpy(self.series[s_end : s_end + self.pred_len]).unsqueeze(-1)
        return x, y


def fit_hamstar(
    train_series: np.ndarray,
    val_series: np.ndarray,
    config: HAMSTARConfig,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> tuple[HAMSTAR, dict[str, float | int]]:
    """Train HAMSTAR on train split with early stopping on validation MSE."""
    set_seed(seed)
    torch_device = torch.device(device)

    train_arr = np.asarray(train_series, dtype=np.float32)
    val_arr = np.asarray(val_series, dtype=np.float32)
    val_context = train_arr[-config.seq_len :]
    val_combined = np.concatenate([val_context, val_arr], axis=0)

    train_ds = _SlidingWindowDataset(train_arr, seq_len=config.seq_len, pred_len=config.pred_len)
    val_ds = _SlidingWindowDataset(val_combined, seq_len=config.seq_len, pred_len=config.pred_len)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Insufficient series length for HAMSTAR (train_windows={len(train_ds)}, "
            f"val_windows={len(val_ds)}, seq_len={config.seq_len}, pred_len={config.pred_len})"
        )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, drop_last=False)

    model = HAMSTAR(config).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epochs_trained = 0

    for epoch in range(1, config.train_epochs + 1):
        epochs_trained = epoch
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(torch_device)
            batch_y = batch_y.to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered in HAMSTAR: {loss.item()}")
            loss.backward()
            optimizer.step()

        model.eval()
        val_sq_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(torch_device)
                batch_y = batch_y.to(torch_device)
                preds = model(batch_x)
                val_sq_sum += float(F.mse_loss(preds, batch_y, reduction="sum").item())
                val_count += batch_y.numel()

        val_loss = val_sq_sum / max(1, val_count)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config.patience:
                break

        # Upstream lradj='type3' schedule
        next_lr = (
            config.learning_rate
            if epoch < 3
            else config.learning_rate * (0.8 ** (epoch - 3))
        )
        for group in optimizer.param_groups:
            group["lr"] = next_lr

    if best_state is not None:
        model.load_state_dict({k: v.to(torch_device) for k, v in best_state.items()})
    model.eval()
    return model, {"best_val_mse": best_val_loss, "epochs_trained": epochs_trained}


def predict_hamstar(
    model: HAMSTAR,
    windows: Sequence[RollingWindow],
    seq_len: int,
    horizon: int,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> list[np.ndarray]:
    """Generate batched rolling-window forecasts using a trained HAMSTAR model."""
    if not windows:
        return []

    torch_device = torch.device(device)
    contexts: list[np.ndarray] = []
    for win in windows:
        ctx = win.context_df["y"].to_numpy(dtype=np.float32)
        if len(ctx) < seq_len:
            pad_width = seq_len - len(ctx)
            ctx = np.pad(ctx, (pad_width, 0), mode="edge")
        else:
            ctx = ctx[-seq_len:]
        contexts.append(ctx)

    x_all = torch.from_numpy(np.stack(contexts, axis=0)).unsqueeze(-1)
    preds_out: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(x_all), batch_size):
            batch_x = x_all[start : start + batch_size].to(torch_device)
            batch_pred = model(batch_x)[:, :horizon, 0].detach().cpu().numpy().astype(np.float64)
            preds_out.extend(row for row in batch_pred)

    return preds_out
