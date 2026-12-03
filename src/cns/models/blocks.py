"""Shared neural network building blocks for CNN-Transformer SDF generators."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_num_groups(channels: int, groups: int) -> int:
    g = min(groups, channels)
    while g > 1 and (channels % g) != 0:
        g -= 1
    return max(1, g)


class CNNBlock(nn.Module):
    """Conv + GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, groups: int = 8) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, bias=False),
            nn.GroupNorm(_safe_num_groups(out_ch, groups), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResBlock(nn.Module):
    """Translation-equivariant 3x3 residual conv block."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        g = _safe_num_groups(channels, groups)
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class SincosPositionalEncoding(nn.Module):
    """Fixed 2D sinusoidal positional encoding for `(grid_h * grid_w)` patch tokens."""

    def __init__(self, grid_h: int, grid_w: int, d_model: int) -> None:
        super().__init__()
        if d_model <= 0 or (d_model % 4) != 0:
            raise ValueError(f"d_model must be a positive multiple of 4 for 2D sincos PE, got {d_model}")
        half = d_model // 4
        freqs = torch.exp(torch.arange(half).float() * (-math.log(10000.0) / max(half, 1)))

        rows = torch.arange(grid_h).float()
        cols = torch.arange(grid_w).float()
        grid_row, grid_col = torch.meshgrid(rows, cols, indexing="ij")

        r_flat = grid_row.flatten()
        c_flat = grid_col.flatten()

        pe = torch.cat(
            [
                torch.sin(r_flat.unsqueeze(1) * freqs.unsqueeze(0)),
                torch.cos(r_flat.unsqueeze(1) * freqs.unsqueeze(0)),
                torch.sin(c_flat.unsqueeze(1) * freqs.unsqueeze(0)),
                torch.cos(c_flat.unsqueeze(1) * freqs.unsqueeze(0)),
            ],
            dim=-1,
        )
        self.register_buffer("pos_embed", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embed[:, : x.size(1), :]


class LocalWindowAttention2D(nn.Module):
    """2D non-overlapping local-window Pre-Norm MHSA + FFN block for 32x32 feature maps."""

    def __init__(
        self,
        channels: int = 192,
        window_size: int = 8,
        num_heads: int = 6,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )
        self.gamma_attn = nn.Parameter(torch.full((1, 1, channels), 1e-2))
        self.gamma_ffn = nn.Parameter(torch.full((1, 1, channels), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h > 0 or pad_w > 0) else x
        hp, wp = x_pad.shape[2], x_pad.shape[3]
        nh, nw = hp // ws, wp // ws

        tok = (
            x_pad.permute(0, 2, 3, 1)
            .reshape(b, nh, ws, nw, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b * nh * nw, ws * ws, c)
        )
        t_norm = self.norm1(tok)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        tok = tok + self.gamma_attn * attn_out
        tok = tok + self.gamma_ffn * self.ffn(self.norm2(tok))

        out = (
            tok.reshape(b, nh, nw, ws, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, hp, wp, c)
            .permute(0, 3, 1, 2)
        )
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out


def warp_tensor(x: torch.Tensor, flow_px: torch.Tensor) -> torch.Tensor:
    """Bilinearly warp `[B, C, H, W]` by pixel displacement `flow_px [B, 2, H, W]`."""
    _, _, h, w = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype),
        torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    dx_norm = flow_px[:, 0] * (2.0 / max(w - 1, 1))
    dy_norm = flow_px[:, 1] * (2.0 / max(h - 1, 1))
    grid = torch.stack([xx.unsqueeze(0) + dx_norm, yy.unsqueeze(0) + dy_norm], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
