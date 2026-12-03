"""Global-Context CNN-Transformer Direct-SDF Generator (`transformer_v45`)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from cns.models.blocks import CNNBlock, ResBlock, SincosPositionalEncoding, warp_tensor
from cns.models.registry import register_model


@register_model("transformer_v45")
class GlobalGlyphTransformerV45(nn.Module):
    """Hybrid CNN-Encoder + 4-Layer Transformer + High-Res CNN-Decoder + Direct SDF Head."""

    arch_name: str = "transformer_v45"

    def __init__(
        self,
        *,
        in_channels: int = 4,
        canvas_size: int = 256,
        patch_size: int = 16,
        d_model: int = 768,
        n_heads: int = 12,
        n_transformer_layers: int = 4,
        ffn_multiplier: int = 4,
        dropout: float = 0.1,
        max_shift_px: float = 14.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.canvas_size = canvas_size
        self.patch_size = patch_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_transformer_layers = n_transformer_layers
        self.max_shift_px = max_shift_px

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
        self.up2 = nn.Sequential(
            CNNBlock(c3 * 2, c2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResBlock(c2),
        )
        self.up1 = nn.Sequential(
            CNNBlock(c2 * 2, c1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResBlock(c1),
        )
        self.up0 = nn.Sequential(
            CNNBlock(c1 * 2, c1 // 2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ResBlock(c1 // 2),
        )

        c_final = c1 // 2
        self.flow_head = nn.Conv2d(c_final, 2, kernel_size=3, padding=1)
        nn.init.normal_(self.flow_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.flow_head.bias)

        self.sdf_head = nn.Sequential(
            CNNBlock(c_final + 2, c1),
            ResBlock(c1),
            nn.Conv2d(c1, 1, kernel_size=3, padding=1),
        )

    def set_mc_dropout(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.MultiheadAttention)):
                m.train(enabled)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.size(2) != self.canvas_size or x.size(3) != self.canvas_size:
            raise ValueError(
                f"Expected input tensor [B, C, {self.canvas_size}, {self.canvas_size}], got {tuple(x.shape)}"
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
        u2 = self.up2(torch.cat([u3, f2], dim=1))
        u1 = self.up1(torch.cat([u2, f1], dim=1))
        u0 = self.up0(torch.cat([u1, f0], dim=1))

        flow_px = self.max_shift_px * torch.tanh(self.flow_head(u0))
        warped_bases = warp_tensor(torch.cat([ch0, ch1], dim=1), flow_px)
        pred_sdf = torch.tanh(self.sdf_head(torch.cat([u0, warped_bases], dim=1)))

        return pred_sdf, flow_px

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
