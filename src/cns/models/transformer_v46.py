"""Global-Context + 32x32 Local-Window Attention + Uncertainty Direct-SDF Generator (`transformer_v46`)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cns.models.blocks import (
    CNNBlock,
    LocalWindowAttention2D,
    ResBlock,
    SincosPositionalEncoding,
    warp_tensor,
)
from cns.models.registry import register_model


@register_model("transformer_v46")
class GlobalGlyphTransformerV46(nn.Module):
    """v4.6 Hybrid CNN-Encoder + 16x16 Global Transformer + 32x32 Local-Window Attention + Uncertainty."""

    arch_name: str = "transformer_v46"

    def __init__(
        self,
        *,
        in_channels: int = 4,
        use_radical_mask: bool = False,
        canvas_size: int = 256,
        patch_size: int = 16,
        d_model: int = 768,
        n_heads: int = 12,
        n_transformer_layers: int = 4,
        ffn_multiplier: int = 4,
        dropout: float = 0.1,
        mc_dropout: float = 0.08,
        max_shift_px: float = 14.0,
        use_local_attn_32: bool = True,
        local_window_size: int = 8,
        use_skip_warp: bool = False,
    ) -> None:
        super().__init__()
        if use_radical_mask and in_channels == 4:
            in_channels = 5
        self.in_channels = in_channels
        self.use_radical_mask = use_radical_mask or (in_channels >= 5)
        self.canvas_size = canvas_size
        self.patch_size = patch_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_transformer_layers = n_transformer_layers
        self.max_shift_px = max_shift_px
        self.use_local_attn_32 = use_local_attn_32
        self.use_skip_warp = use_skip_warp

        if canvas_size <= 0 or (canvas_size % patch_size) != 0:
            raise ValueError(f"canvas_size ({canvas_size}) must be a positive multiple of patch_size ({patch_size})")
        self.grid_h = canvas_size // patch_size
        self.grid_w = canvas_size // patch_size

        c1, c2, c3, c4 = 48, 96, 192, 384

        self.stem = nn.Sequential(CNNBlock(in_channels, c1, kernel_size=7, stride=2), ResBlock(c1))
        self.down1 = nn.Sequential(CNNBlock(c1, c2, kernel_size=3, stride=2), ResBlock(c2))
        self.down2 = nn.Sequential(CNNBlock(c2, c3, kernel_size=3, stride=2), ResBlock(c3))
        self.down3 = nn.Sequential(CNNBlock(c3, c4, kernel_size=3, stride=2), ResBlock(c4))

        self.patch_conv = nn.Conv2d(c4, d_model, kernel_size=1, bias=False)
        self.pos_enc = SincosPositionalEncoding(self.grid_h, self.grid_w, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ffn_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_transformer_layers, enable_nested_tensor=False
        )
        self.unpatch_conv = nn.Conv2d(d_model, c4, kernel_size=1, bias=False)

        self.up3 = nn.Sequential(
            CNNBlock(c4 * 2, c3),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResBlock(c3),
        )
        self.local_attn_32 = (
            LocalWindowAttention2D(
                channels=c3,
                window_size=local_window_size,
                num_heads=6,
                mlp_ratio=2.0,
                dropout=dropout,
            )
            if use_local_attn_32
            else nn.Identity()
        )
        self.mc_drop3 = nn.Dropout2d(p=mc_dropout) if mc_dropout > 0 else nn.Identity()

        self.up2 = nn.Sequential(
            CNNBlock(c3 * 2, c2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResBlock(c2),
        )
        self.mc_drop2 = nn.Dropout2d(p=mc_dropout * 0.75) if mc_dropout > 0 else nn.Identity()

        self.up1 = nn.Sequential(
            CNNBlock(c2 * 2, c1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResBlock(c1),
        )
        self.mc_drop1 = nn.Dropout2d(p=mc_dropout * 0.5) if mc_dropout > 0 else nn.Identity()

        self.up0 = nn.Sequential(
            CNNBlock(c1 * 2, c1 // 2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResBlock(c1 // 2),
        )

        c_final = c1 // 2
        if self.use_skip_warp:
            self.coarse_flow_head = nn.Conv2d(c2, 2, kernel_size=3, padding=1)
            nn.init.normal_(self.coarse_flow_head.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.coarse_flow_head.bias)
            self.skip_gate1 = nn.Conv2d(c2, c2, kernel_size=1)
            nn.init.zeros_(self.skip_gate1.weight)
            nn.init.constant_(self.skip_gate1.bias, 1.0)
            self.skip_gate0 = nn.Conv2d(c1, c1, kernel_size=1)
            nn.init.zeros_(self.skip_gate0.weight)
            nn.init.constant_(self.skip_gate0.bias, 1.0)

        self.flow_head = nn.Conv2d(c_final, 2, kernel_size=3, padding=1)
        nn.init.normal_(self.flow_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.flow_head.bias)

        self.sdf_head = nn.Sequential(
            CNNBlock(c_final + 2, c1),
            ResBlock(c1),
            nn.Conv2d(c1, 1, kernel_size=3, padding=1),
        )

        self.uncertainty_head = nn.Sequential(
            CNNBlock(c_final + 2, c_final),
            nn.Conv2d(c_final, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.uncertainty_head[-1].weight)
        nn.init.constant_(self.uncertainty_head[-1].bias, -2.5)

    def set_mc_dropout(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.MultiheadAttention)):
                m.train(enabled)

    def forward(
        self,
        x: torch.Tensor,
        return_uncertainty: bool = True,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        if x.ndim != 4 or x.size(2) != self.canvas_size or x.size(3) != self.canvas_size:
            raise ValueError(
                f"Expected input tensor [B, C, {self.canvas_size}, {self.canvas_size}], got {tuple(x.shape)}"
            )
        if x.size(1) < self.in_channels:
            pad_c = self.in_channels - x.size(1)
            x = torch.cat(
                [x, torch.zeros((x.size(0), pad_c, x.size(2), x.size(3)), device=x.device, dtype=x.dtype)],
                dim=1,
            )

        ch0 = x[:, 0:1]
        ch1 = x[:, 1:2]

        f0 = self.stem(x)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)

        b = x.size(0)
        f3_proj = self.patch_conv(f3)
        tokens = f3_proj.permute(0, 2, 3, 1).reshape(b, self.grid_h * self.grid_w, self.d_model)
        tokens = self.transformer(self.pos_enc(tokens))
        spatial = tokens.reshape(b, self.grid_h, self.grid_w, self.d_model).permute(0, 3, 1, 2)
        spatial = self.unpatch_conv(spatial)

        u3 = self.up3(torch.cat([spatial, f3], dim=1))
        u3 = self.mc_drop3(self.local_attn_32(u3))
        u2 = self.mc_drop2(self.up2(torch.cat([u3, f2], dim=1)))

        if self.use_skip_warp:
            # Coarse optical flow at 64x64 (in 256-px units) guided by Transformer + local_attn_32
            # [B, c2, 64, 64] -> [B, 2, 64, 64]
            raw_flow_64 = self.coarse_flow_head(u2)
            flow_64_px = self.max_shift_px * torch.tanh(raw_flow_64)
            # Warp f1 [B, c2, 64, 64] using scaled flow (64 / canvas_size) + learned spatial gate
            f1_w = warp_tensor(f1, flow_64_px * (float(f1.size(2)) / float(self.canvas_size)))
            f1_in = f1_w * torch.sigmoid(self.skip_gate1(u2))
            u1 = self.mc_drop1(self.up1(torch.cat([u2, f1_in], dim=1)))

            # Upsample coarse flow to 128x128 and warp f0 [B, c1, 128, 128]
            flow_128_px = F.interpolate(flow_64_px, size=f0.shape[-2:], mode="bilinear", align_corners=False)
            f0_w = warp_tensor(f0, flow_128_px * (float(f0.size(2)) / float(self.canvas_size)))
            f0_in = f0_w * torch.sigmoid(self.skip_gate0(u1))
            u0 = self.up0(torch.cat([u1, f0_in], dim=1))

            # Residual flow refinement at full resolution [B, 2, 256, 256]
            raw_flow_256 = (
                F.interpolate(raw_flow_64, size=u0.shape[-2:], mode="bilinear", align_corners=False)
                + self.flow_head(u0)
            )
            flow_px = self.max_shift_px * torch.tanh(raw_flow_256)
        else:
            u1 = self.mc_drop1(self.up1(torch.cat([u2, f1], dim=1)))
            u0 = self.up0(torch.cat([u1, f0], dim=1))
            flow_px = self.max_shift_px * torch.tanh(self.flow_head(u0))

        warped_bases = warp_tensor(torch.cat([ch0, ch1], dim=1), flow_px)
        head_in = torch.cat([u0, warped_bases], dim=1)
        pred_sdf = torch.tanh(self.sdf_head(head_in))

        if not return_uncertainty:
            return pred_sdf, flow_px

        pred_logvar = self.uncertainty_head(head_in).clamp(-6.0, 2.0)
        return pred_sdf, flow_px, pred_logvar

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_v45_weights_into_v46(
    model: GlobalGlyphTransformerV46,
    ckpt_path: str | Path,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, int]:
    """Load a v4.5 or v4.6 checkpoint (envelope or bare state_dict) into `GlobalGlyphTransformerV46`."""
    raw = torch.load(str(ckpt_path), map_location=map_location, weights_only=True)
    if isinstance(raw, dict):
        if "state_dict" in raw and isinstance(raw["state_dict"], dict):
            raw_state = raw["state_dict"]
        elif "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
            raw_state = raw["model_state_dict"]
        else:
            raw_state = raw
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw)}")

    dst_state = model.state_dict()
    loaded, expanded, skipped = 0, 0, 0
    for k, v in raw_state.items():
        if k not in dst_state or not isinstance(v, torch.Tensor):
            skipped += 1
            continue
        if dst_state[k].shape == v.shape:
            dst_state[k].copy_(v)
            loaded += 1
        elif (
            k == "stem.0.net.0.weight"
            and v.ndim == 4
            and dst_state[k].ndim == 4
            and dst_state[k].shape[0] == v.shape[0]
            and dst_state[k].shape[2:] == v.shape[2:]
        ):
            c_copy = min(dst_state[k].shape[1], v.shape[1])
            dst_state[k].zero_()
            dst_state[k][:, :c_copy].copy_(v[:, :c_copy])
            expanded += 1
        else:
            skipped += 1

    model.load_state_dict(dst_state)
    return {"loaded": loaded, "expanded": expanded, "skipped": skipped, "total_dst": len(dst_state)}
