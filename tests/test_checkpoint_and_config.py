"""Tests for YAML config inheritance/overrides and v2/legacy checkpoint envelope contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cns.config.loader import load_config
from cns.models.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointMeta,
    load_checkpoint,
    save_checkpoint,
)
from cns.models.transformer_v46 import GlobalGlyphTransformerV46


def test_yaml_config_inheritance_and_cli_overrides(repo_root: Path) -> None:
    cfg_default = load_config(repo_root / "configs" / "default.yaml")
    assert cfg_default.canvas.canvas_size == 256
    assert cfg_default.canvas.padding == 96.0

    cfg_bmp = load_config(
        repo_root / "configs" / "bmp-sampling.yaml",
        overrides=["inference.bmp_size=512", "inference.bmp_binary=true"],
    )
    assert cfg_bmp.inference.bmp_size == 512
    assert cfg_bmp.inference.bmp_binary is True
    assert cfg_bmp.canvas.canvas_size == 256  # inherited from default.yaml


def test_v2_checkpoint_roundtrip_and_conflict_warning(tmp_path: Path) -> None:
    # Build a small fast v4.6 model (d_model=64, 1 layer, canvas_size=64) to keep CPU test <0.2s
    model = GlobalGlyphTransformerV46(
        in_channels=5,
        use_radical_mask=True,
        canvas_size=256,
        d_model=768,
        n_heads=12,
        n_transformer_layers=4,
        use_local_attn_32=True,
    )
    meta = CheckpointMeta(
        arch="transformer_v46",
        in_channels=5,
        use_radical_mask=True,
        use_local_attn_32=True,
        canvas_size=256,
        padding=96.0,
        trunc_px=16.0,
        max_shift_px=14.0,
        noto_weight=300,
        noto_font="NotoSansCJK-VF.ttc",
        version="4.9.0-test",
    )
    ckpt_path = tmp_path / "test_v2.pt"
    save_checkpoint(ckpt_path, model, meta)

    # 1. Load without overrides -> auto-populated from metadata, zero warnings
    warns: list[str] = []
    loaded = load_checkpoint(ckpt_path, device="cpu", warn_fn=warns.append)
    assert loaded.schema_version == CHECKPOINT_SCHEMA_VERSION
    assert loaded.meta.is_legacy is False
    assert loaded.resolved_meta.noto_weight == 300
    assert loaded.resolved_meta.in_channels == 5
    assert loaded.resolved_meta.use_local_attn_32 is True
    assert warns == []

    # 2. Load with conflicting explicit CLI override -> emits warning AND honors user override
    warns2: list[str] = []
    loaded2 = load_checkpoint(
        ckpt_path,
        device="cpu",
        overrides={"noto_weight": 400, "max_shift_px": 16.0},
        warn_fn=warns2.append,
    )
    assert loaded2.resolved_meta.noto_weight == 400
    assert loaded2.resolved_meta.max_shift_px == 16.0
    assert len(warns2) == 2
    assert "noto_weight=400" in warns2[0]
    assert "300" in warns2[0]


def test_legacy_bare_state_dict_transparent_load(archived_v45_ckpt: Path | None) -> None:
    if archived_v45_ckpt is None:
        pytest.skip("Archived 4.5.0 checkpoint not present locally")
    warns: list[str] = []
    loaded = load_checkpoint(archived_v45_ckpt, device="cpu", warn_fn=warns.append)
    assert loaded.schema_version == 1
    assert loaded.meta.is_legacy is True
    assert loaded.meta.arch == "transformer_v45"
    assert loaded.meta.in_channels == 4
    assert loaded.meta.canvas_size == 256
    assert warns == []
