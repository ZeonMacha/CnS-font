"""Self-describing checkpoint envelope (v2) with transparent legacy bare state_dict adapter."""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from cns.models.registry import build_model

CHECKPOINT_SCHEMA_VERSION = 2
_TZ_CN = timezone(timedelta(hours=8))


@dataclass
class CheckpointMeta:
    """Self-describing metadata stored inside v2 checkpoint envelopes."""

    arch: str = "transformer_v46"
    in_channels: int = 4
    use_radical_mask: bool = False
    use_local_attn_32: bool = True
    canvas_size: int = 256
    padding: float = 96.0
    trunc_px: float = 16.0
    max_shift_px: float = 14.0
    noto_weight: Optional[int] = None
    noto_font: str = ""
    version: str = ""
    created_at: str = ""
    is_legacy: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CheckpointMeta":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class LoadedCheckpoint:
    model: nn.Module
    meta: CheckpointMeta
    resolved_meta: CheckpointMeta
    schema_version: int
    warnings: List[str] = field(default_factory=list)


def infer_meta_from_state_dict(state: Dict[str, Any]) -> CheckpointMeta:
    """Transparently infer architecture metadata from a legacy bare `state_dict`."""
    is_v46 = any(k.startswith(("uncertainty_head.", "local_attn_32.")) for k in state.keys())
    has_local_attn = any(k.startswith("local_attn_32.") for k in state.keys())
    stem_w = state.get("stem.0.net.0.weight")
    in_ch = int(stem_w.shape[1]) if stem_w is not None else 4

    canvas_size = 256
    pos_embed = state.get("pos_enc.pos_embed")
    if pos_embed is not None and pos_embed.ndim == 3:
        grid = int(round(math.sqrt(int(pos_embed.shape[1]))))
        if grid * grid == int(pos_embed.shape[1]):
            canvas_size = grid * 16

    return CheckpointMeta(
        arch="transformer_v46" if is_v46 else "transformer_v45",
        in_channels=in_ch,
        use_radical_mask=(in_ch >= 5),
        use_local_attn_32=has_local_attn if is_v46 else False,
        canvas_size=canvas_size,
        padding=96.0,
        trunc_px=16.0 * (canvas_size / 256.0),
        max_shift_px=14.0,
        noto_weight=None,
        is_legacy=True,
    )


def extract_checkpoint_payload(
    ckpt_path: str | Path,
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[Dict[str, torch.Tensor], CheckpointMeta, int]:
    """Read either a v2 self-describing envelope or a legacy bare `state_dict`."""
    raw = torch.load(str(ckpt_path), map_location=map_location, weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint format in {ckpt_path}: {type(raw)}")

    if "schema_version" in raw and "state_dict" in raw:
        schema_ver = int(raw["schema_version"])
        meta = CheckpointMeta.from_dict(dict(raw.get("meta", {})))
        meta.is_legacy = False
        return raw["state_dict"], meta, schema_ver

    if "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
        state = raw["model_state_dict"]
        meta = infer_meta_from_state_dict(state)
        return state, meta, 1

    # Legacy bare state_dict
    meta = infer_meta_from_state_dict(raw)
    return raw, meta, 1


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    meta: Optional[CheckpointMeta] = None,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a model inside a self-describing v2 checkpoint envelope (`weights_only=True` safe)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if meta is None:
        arch = getattr(model, "arch_name", "transformer_v46")
        meta = CheckpointMeta(
            arch=arch,
            in_channels=int(getattr(model, "in_channels", 4)),
            use_radical_mask=bool(getattr(model, "use_radical_mask", False)),
            use_local_attn_32=bool(getattr(model, "use_local_attn_32", False)),
            canvas_size=int(getattr(model, "canvas_size", 256)),
            max_shift_px=float(getattr(model, "max_shift_px", 14.0)),
        )
    if not meta.created_at:
        meta.created_at = datetime.now(_TZ_CN).isoformat(timespec="seconds")
    if extra:
        meta.extra = {**meta.extra, **extra}
    meta.is_legacy = False

    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "meta": meta.to_dict(),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, str(out_p))
    return out_p


def _default_warn(msg: str) -> None:
    print(f"[Checkpoint Warning] {msg}", file=sys.stderr, flush=True)


def load_checkpoint(
    ckpt_path: str | Path,
    *,
    device: Union[str, torch.device] = "cpu",
    overrides: Optional[Dict[str, Any]] = None,
    warn_fn: Optional[Callable[[str], None]] = _default_warn,
    eval_mode: bool = True,
) -> LoadedCheckpoint:
    """Load a v2 envelope or legacy bare `state_dict` checkpoint.

    Auto-populates inference/model defaults from checkpoint metadata. If the caller passes
    explicit non-`None` overrides that conflict with recorded checkpoint metadata, logs a
    clear warning and honors the explicit user override.
    """
    dev = torch.device(device)
    state, meta, schema_ver = extract_checkpoint_payload(ckpt_path, map_location=dev)
    resolved = CheckpointMeta.from_dict(meta.to_dict())
    warns: List[str] = []

    ov = {k: v for k, v in (overrides or {}).items() if v is not None}
    for key, user_val in ov.items():
        if not hasattr(resolved, key):
            continue
        meta_val = getattr(meta, key)
        if not meta.is_legacy and meta_val is not None and meta_val != user_val:
            msg = (
                f"Explicit override '{key}={user_val}' conflicts with checkpoint metadata "
                f"'{key}={meta_val}' ({Path(ckpt_path).name}); honoring user override."
            )
            warns.append(msg)
            if warn_fn is not None:
                warn_fn(msg)
        setattr(resolved, key, user_val)

    # Keep trunc_px scaled proportionally if canvas_size changed and trunc_px was not explicitly overridden
    if "canvas_size" in ov and "trunc_px" not in ov:
        resolved.trunc_px = 16.0 * (resolved.canvas_size / 256.0)

    # Instantiate model via registry using structural dims from checkpoint weights
    if resolved.arch == "transformer_v46":
        model = build_model(
            "transformer_v46",
            in_channels=meta.in_channels,
            use_radical_mask=meta.use_radical_mask,
            canvas_size=meta.canvas_size,
            max_shift_px=resolved.max_shift_px,
            use_local_attn_32=meta.use_local_attn_32,
        ).to(dev)
    elif resolved.arch == "transformer_v45":
        model = build_model(
            "transformer_v45",
            in_channels=meta.in_channels,
            canvas_size=meta.canvas_size,
            max_shift_px=resolved.max_shift_px,
        ).to(dev)
    else:
        model = build_model(
            resolved.arch,
            in_channels=meta.in_channels,
            canvas_size=meta.canvas_size,
            max_shift_px=resolved.max_shift_px,
        ).to(dev)

    model.load_state_dict(state)
    if eval_mode:
        model.eval()

    return LoadedCheckpoint(
        model=model,
        meta=meta,
        resolved_meta=resolved,
        schema_version=schema_ver,
        warnings=warns,
    )
