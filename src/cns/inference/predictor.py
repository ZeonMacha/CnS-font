"""Unified lazy-torch SDF Predictor supporting v4.5/v4.6, 4ch/5ch, v2 envelope & legacy checkpoints."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from cns.features.channels import (
    build_deskinned_channels,
    build_radical_mask_channel,
    pack_input_tensor,
)
from cns.geometry.types import DrawCmd


@dataclass
class SDFPrediction:
    """Single predicted 2D normalized SDF (plus optional heteroscedastic log-variance)."""

    sdf: np.ndarray
    label: str = "base"
    logvar: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class PredictorProtocol(Protocol):
    """Minimal predictor interface enabling clean dependency injection and fast unit tests."""

    canvas_size: int
    padding: float
    trunc_px: float
    in_channels: int

    def build_base_features(self, ch: str, ref_cmds: List[DrawCmd]) -> Any: ...

    def predict_tensors(
        self, xs: Sequence[np.ndarray], *, mc_dropout: bool = False
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]: ...


def infer_version_tag(ckpt_path: str | Path) -> str:
    """Infer a concise version tag from checkpoint filename."""
    stem = Path(ckpt_path).stem
    stem = re.sub(r"_zh_sdf(?:_global|_light|_s\d+)?", "", stem)
    stem = re.sub(r"^zh-sdf-global-", "", stem)
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", stem).strip("._-")
    return stem or "unknown"


class SDFPredictor:
    """Unified lazy-torch neural SDF predictor driven by self-describing checkpoint metadata."""

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        device: Optional[str] = None,
        canvas_size: Optional[int] = None,
        padding: Optional[float] = None,
        max_shift_px: Optional[float] = None,
        noto_weight: Optional[int] = None,
        ids_map: Optional[Dict[str, str]] = None,
        warn_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        import torch
        from cns.models.checkpoint import load_checkpoint

        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ids_map = ids_map or {}

        overrides = {
            "canvas_size": canvas_size,
            "padding": padding,
            "max_shift_px": max_shift_px,
            "noto_weight": noto_weight,
        }
        kwargs: Dict[str, Any] = {"device": self.device, "overrides": overrides, "eval_mode": True}
        if warn_fn is not None:
            kwargs["warn_fn"] = warn_fn

        loaded = load_checkpoint(self.ckpt_path, **kwargs)
        self.model = loaded.model
        self.meta = loaded.meta
        self.resolved_meta = loaded.resolved_meta
        self.schema_version = loaded.schema_version
        self.warnings = list(loaded.warnings)

        self.arch = self.resolved_meta.arch
        self.is_v46 = self.arch == "transformer_v46"
        self.in_channels = int(self.resolved_meta.in_channels)
        self.canvas_size = int(self.resolved_meta.canvas_size)
        self.padding = float(self.resolved_meta.padding)
        self.trunc_px = float(self.resolved_meta.trunc_px)
        self.max_shift_px = float(self.resolved_meta.max_shift_px)
        self.noto_weight = self.resolved_meta.noto_weight
        self._lock = threading.RLock()

    def build_base_features(self, ch: str, ref_cmds: List[DrawCmd]) -> "BaseFeatures":
        from cns.inference.perturbations import BaseFeatures

        sl, dtu, c2, s2 = build_deskinned_channels(
            ref_cmds,
            canvas_size=self.canvas_size,
            padding=self.padding,
            trunc_px=self.trunc_px,
        )
        rmask = (
            build_radical_mask_channel(ch, self.ids_map, self.canvas_size)
            if self.in_channels >= 5
            else None
        )
        return BaseFeatures(
            char=ch,
            ref_cmds=ref_cmds,
            sdf_light=sl,
            dt_skel_u=dtu,
            cos2t=c2,
            sin2t=s2,
            radical_mask=rmask,
            canvas_size=self.canvas_size,
            padding=self.padding,
            trunc_px=self.trunc_px,
        )

    def pack_tensor(
        self,
        base: "BaseFeatures",
        *,
        dw: float = 0.0,
        r_u: float = 40.0,
    ) -> np.ndarray:
        return pack_input_tensor(
            base.sdf_light,
            base.dt_skel_u,
            base.cos2t,
            base.sin2t,
            uniform_half_width_u=r_u,
            canvas_size=base.canvas_size,
            padding=base.padding,
            trunc_px=base.trunc_px,
            sdf_shift=dw,
            radical_mask=base.radical_mask,
        )

    def predict_tensors(
        self,
        xs: Sequence[np.ndarray],
        *,
        mc_dropout: bool = False,
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]:
        import torch

        if not xs:
            return [], []

        with self._lock:
            if mc_dropout and hasattr(self.model, "set_mc_dropout"):
                self.model.set_mc_dropout(True)
            elif mc_dropout:
                for m in self.model.modules():
                    if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.MultiheadAttention)):
                        m.train(True)

            try:
                amp_dtype = (
                    torch.bfloat16
                    if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
                    else torch.float16
                )
                xt = torch.from_numpy(np.stack(xs, axis=0)).to(self.device)
                with torch.no_grad():
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=amp_dtype,
                        enabled=(self.device.type == "cuda"),
                    ):
                        if self.is_v46:
                            pred_t, _, lv_t = self.model(xt, return_uncertainty=True)
                            lv_np = lv_t[:, 0].float().cpu().numpy()
                        else:
                            pred_t, _ = self.model(xt)
                            lv_np = None

                pred_np = pred_t[:, 0].float().cpu().numpy()
            finally:
                if mc_dropout:
                    self.model.eval()

        sdfs = [pred_np[i] for i in range(len(xs))]
        lvs = [lv_np[i] if lv_np is not None else None for i in range(len(xs))]
        return sdfs, lvs

    def predict_raw_sdfs(
        self,
        ch: str,
        ref_cmds: List[DrawCmd],
        *,
        dw: float = 0.0,
        r_u: float = 40.0,
        num_samples: int = 1,
        mc_dropout: bool = False,
        jitter: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> List[np.ndarray]:
        """Convenience batched raw normalized SDF `[-1, 1]` inference."""
        n = max(1, int(num_samples))
        base = self.build_base_features(ch, ref_cmds)
        if jitter:
            g = rng if rng is not None else np.random.default_rng()
            xs = [
                self.pack_tensor(
                    base,
                    dw=dw + float(g.uniform(-0.03, 0.03)),
                    r_u=r_u + float(g.uniform(-2.5, 2.5)),
                )
                for _ in range(n)
            ]
        else:
            x0 = self.pack_tensor(base, dw=dw, r_u=r_u)
            xs = [x0 for _ in range(n)]
        sdfs, _ = self.predict_tensors(xs, mc_dropout=mc_dropout)
        return sdfs

    def predict_raw_sdf(
        self,
        ch: str,
        ref_cmds: List[DrawCmd],
        *,
        dw: float = 0.0,
        r_u: float = 40.0,
        mc_dropout: bool = False,
    ) -> np.ndarray:
        return self.predict_raw_sdfs(
            ch,
            ref_cmds,
            dw=dw,
            r_u=r_u,
            num_samples=1,
            mc_dropout=mc_dropout,
            jitter=False,
        )[0]
