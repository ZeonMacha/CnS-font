"""Self-describing checkpoint envelope (v2) with transparent legacy bare state_dict adapter."""

from __future__ import annotations

import math
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from cns.models.registry import build_model
from cns.runtime.lineage import atomic_write_path

CHECKPOINT_SCHEMA_VERSION = 2
_TZ_CN = timezone(timedelta(hours=8))
_STRUCTURAL_META_KEYS = frozenset(
    {
        "arch",
        "in_channels",
        "use_radical_mask",
        "use_local_attn_32",
        "use_skip_warp",
        "canvas_size",
        "d_model",
        "n_heads",
        "n_transformer_layers",
    }
)


def _to_safe_primitive(obj: Any) -> Any:
    """Recursively convert metadata values to pure Python primitives safe for `weights_only=True`."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_safe_primitive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_safe_primitive(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _to_safe_primitive(obj.item())
        except Exception:
            pass
    return str(obj)


@dataclass
class CheckpointMeta:
    """Self-describing metadata stored inside v2 checkpoint envelopes."""

    arch: str = "transformer_v46"
    in_channels: int = 4
    use_radical_mask: bool = False
    use_local_attn_32: bool = True
    use_skip_warp: bool = False
    canvas_size: int = 256
    d_model: int = 768
    n_heads: int = 12
    n_transformer_layers: int = 4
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
        return _to_safe_primitive(asdict(self))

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
    has_skip_warp = any(k.startswith("coarse_flow_head.") for k in state.keys())
    stem_w = state.get("stem.0.net.0.weight")
    in_ch = int(stem_w.shape[1]) if stem_w is not None else 4

    canvas_size = 256
    d_model = 768
    pos_embed = state.get("pos_enc.pos_embed")
    if pos_embed is not None and pos_embed.ndim == 3:
        grid = int(round(math.sqrt(int(pos_embed.shape[1]))))
        if grid * grid == int(pos_embed.shape[1]):
            canvas_size = grid * 16
        d_model = int(pos_embed.shape[2])
    elif "patch_conv.weight" in state and hasattr(state["patch_conv.weight"], "shape"):
        d_model = int(state["patch_conv.weight"].shape[0])

    layer_indices = [
        int(m.group(1))
        for k in state.keys()
        for m in (re.match(r"^transformer\.layers\.(\d+)\.", k),)
        if m is not None
    ]
    n_layers = (max(layer_indices) + 1) if layer_indices else 4
    n_heads = 12 if (d_model % 12 == 0) else (8 if d_model % 8 == 0 else (4 if d_model % 4 == 0 else 1))

    return CheckpointMeta(
        arch="transformer_v46" if is_v46 else "transformer_v45",
        in_channels=in_ch,
        use_radical_mask=(in_ch >= 5),
        use_local_attn_32=has_local_attn if is_v46 else False,
        use_skip_warp=has_skip_warp if is_v46 else False,
        canvas_size=canvas_size,
        d_model=d_model,
        n_heads=n_heads,
        n_transformer_layers=n_layers,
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
        meta_copy = CheckpointMeta(
            arch=arch,
            in_channels=int(getattr(model, "in_channels", 4)),
            use_radical_mask=bool(getattr(model, "use_radical_mask", False)),
            use_local_attn_32=bool(getattr(model, "use_local_attn_32", False)),
            use_skip_warp=bool(getattr(model, "use_skip_warp", False)),
            canvas_size=int(getattr(model, "canvas_size", 256)),
            d_model=int(getattr(model, "d_model", 768)),
            n_heads=int(getattr(model, "n_heads", 12)),
            n_transformer_layers=int(getattr(model, "n_transformer_layers", 4)),
            max_shift_px=float(getattr(model, "max_shift_px", 14.0)),
        )
    else:
        meta_copy = CheckpointMeta.from_dict(meta.to_dict())
    if not meta_copy.created_at:
        meta_copy.created_at = datetime.now(_TZ_CN).isoformat(timespec="seconds")
    if extra:
        meta_copy.extra = {**meta_copy.extra, **_to_safe_primitive(extra)}
    meta_copy.is_legacy = False

    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "meta": meta_copy.to_dict(),
        "state_dict": model.state_dict(),
    }
    with atomic_write_path(out_p, suffix=".pt.tmp") as tmp_p:
        torch.save(payload, str(tmp_p))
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
        if key in _STRUCTURAL_META_KEYS and meta_val != user_val:
            raise ValueError(
                f"Cannot override structural checkpoint dimension '{key}' from {meta_val!r} to {user_val!r} "
                f"for {Path(ckpt_path).name}: tensor shapes are fixed by saved weights."
            )
        if not meta.is_legacy and meta_val is not None and meta_val != user_val:
            msg = (
                f"Explicit override '{key}={user_val}' conflicts with checkpoint metadata "
                f"'{key}={meta_val}' ({Path(ckpt_path).name}); honoring user override."
            )
            warns.append(msg)
            if warn_fn is not None:
                warn_fn(msg)
        setattr(resolved, key, user_val)

    # Instantiate model via registry using structural dims from checkpoint weights
    if meta.arch == "transformer_v46":
        model = build_model(
            "transformer_v46",
            in_channels=meta.in_channels,
            use_radical_mask=meta.use_radical_mask,
            canvas_size=meta.canvas_size,
            d_model=meta.d_model,
            n_heads=meta.n_heads,
            n_transformer_layers=meta.n_transformer_layers,
            max_shift_px=resolved.max_shift_px,
            use_local_attn_32=meta.use_local_attn_32,
            use_skip_warp=meta.use_skip_warp,
        ).to(dev)
    elif meta.arch == "transformer_v45":
        model = build_model(
            "transformer_v45",
            in_channels=meta.in_channels,
            canvas_size=meta.canvas_size,
            d_model=meta.d_model,
            n_heads=meta.n_heads,
            n_transformer_layers=meta.n_transformer_layers,
            max_shift_px=resolved.max_shift_px,
        ).to(dev)
    else:
        model = build_model(
            meta.arch,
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
