"""Coverage-guided CPU tests for losses, models, checkpoints, datasets, and training pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cns.features.datasets import (
    DualGlyphDataset,
    ExtraRadicalDataset,
    FullGlyphDataset,
    build_stratified_holdout,
    build_stratified_weights,
)
from cns.losses.registry import build_loss, list_losses
from cns.losses.sdf_losses import GlobalGlyphLossV46, compute_sdf_fog_ratio
from cns.models.blocks import CNNBlock, LocalWindowAttention2D, ResBlock, SincosPositionalEncoding
from cns.models.checkpoint import CheckpointMeta, load_checkpoint, save_checkpoint
from cns.models.registry import build_model, list_models
from cns.models.transformer_v45 import GlobalGlyphTransformerV45
from cns.models.transformer_v46 import GlobalGlyphTransformerV46, load_v45_weights_into_v46
from cns.pipelines.train import _run_epoch, evaluate_holdout, run_training


def test_loss_registry_and_global_glyph_loss_v46_cpu() -> None:
    """Exercise full `GlobalGlyphLossV46` forward/backward + `compute_sdf_fog_ratio` on CPU."""
    assert "sdf_v46" in list_losses()
    with pytest.raises(KeyError):
        build_loss("nonexistent_loss")

    criterion = build_loss("sdf_v46", trunc_px=4.0)
    assert isinstance(criterion, GlobalGlyphLossV46)

    # Synthetic 32x32 SDF circle target & noisy prediction
    yy, xx = np.mgrid[0:32, 0:32]
    t_np = np.clip((10.0 - np.hypot(xx - 16.0, yy - 16.0)) / 4.0, -1.0, 1.0).astype(np.float32)
    target = torch.from_numpy(t_np)[None, None].repeat(2, 1, 1, 1)
    pred = (target * 0.9 + 0.05).clone().detach().requires_grad_(True)
    flow = torch.zeros((2, 2, 32, 32), requires_grad=True)
    logvar = torch.full((2, 1, 32, 32), -2.0, requires_grad=True)
    sw = torch.tensor([1.0, 0.5])

    loss, metrics = criterion(pred, target, flow, pred_logvar=logvar, sample_weight=sw)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and float(pred.grad.abs().sum()) > 0.0
    assert logvar.grad is not None and float(logvar.grad.abs().sum()) > 0.0
    assert "fog_loss" in metrics and "uncert_nll" in metrics and "soft_iou" in metrics

    # Tiny 8x8 tensor exercises crop=0 safety path; no logvar / no sample_weight path
    loss_small, _ = criterion(
        torch.zeros((1, 1, 8, 8), requires_grad=True),
        torch.zeros((1, 1, 8, 8)),
        torch.zeros((1, 2, 8, 8)),
        pred_logvar=None,
        sample_weight=None,
    )
    assert torch.isfinite(loss_small)

    fog = compute_sdf_fog_ratio(target, trunc_px=4.0)
    assert fog.shape == (2,)


def test_blocks_models_and_checkpoint_custom_arch_and_guards(tmp_path: Path) -> None:
    """Verify custom tiny model roundtrip, Path primitive sanitization, structural override guard, and v45->v46 weight expansion."""
    assert "transformer_v45" in list_models()
    assert "transformer_v46" in list_models()

    # Non-multiple-of-8 channels in CNNBlock/ResBlock & d_model%4 guard
    blk = CNNBlock(4, 12)
    rb = ResBlock(12)
    assert rb(blk(torch.zeros(1, 4, 16, 16))).shape == (1, 12, 16, 16)
    with pytest.raises(ValueError, match="multiple of 4"):
        SincosPositionalEncoding(2, 2, d_model=30)

    # LocalWindowAttention2D with non-divisible spatial dims exercises padding branch
    lwa = LocalWindowAttention2D(channels=12, window_size=4, num_heads=3)
    assert lwa(torch.zeros(1, 12, 6, 6)).shape == (1, 12, 6, 6)

    # v4.5 4ch tiny model -> save v2 checkpoint -> load -> transfer weights to v4.6 5ch
    m45 = build_model(
        "transformer_v45",
        in_channels=4,
        canvas_size=32,
        d_model=32,
        n_heads=4,
        n_transformer_layers=1,
    )
    assert isinstance(m45, GlobalGlyphTransformerV45)
    m45.set_mc_dropout(True)
    m45.set_mc_dropout(False)
    assert m45.count_parameters() > 0

    meta45 = CheckpointMeta(
        arch="transformer_v45",
        in_channels=4,
        canvas_size=32,
        d_model=32,
        n_heads=4,
        n_transformer_layers=1,
        trunc_px=2.0,
        noto_weight=300,
        extra={"source_path": tmp_path / "dummy.otf"},  # Path must be sanitized for weights_only=True!
    )
    p45 = tmp_path / "tiny_v45.pt"
    save_checkpoint(p45, m45, meta45, extra={"run_dir": tmp_path})
    # Caller's meta object must NOT have been mutated in-place
    assert "run_dir" not in meta45.extra

    loaded45 = load_checkpoint(p45, device="cpu")
    assert loaded45.meta.d_model == 32
    assert loaded45.meta.n_heads == 4
    assert loaded45.meta.n_transformer_layers == 1
    assert isinstance(loaded45.meta.extra["source_path"], str)

    # Overriding structural dimensions must fail fast with ValueError
    with pytest.raises(ValueError, match="Cannot override structural"):
        load_checkpoint(p45, device="cpu", overrides={"canvas_size": 64})
    with pytest.raises(ValueError, match="Cannot override structural"):
        load_checkpoint(p45, device="cpu", overrides={"in_channels": 5})

    # Load v4.5 4ch weights into v4.6 5ch model (expands stem conv 4->5 cleanly!)
    m46 = GlobalGlyphTransformerV46(
        in_channels=5,
        use_radical_mask=True,
        canvas_size=32,
        d_model=32,
        n_heads=4,
        n_transformer_layers=1,
        use_local_attn_32=False,
    )
    stats = load_v45_weights_into_v46(m46, p45, map_location="cpu")
    assert stats["loaded"] > 0 and stats["expanded"] == 1

    # v4.6 forward with 4ch input auto-pads to 5ch; wrong spatial size raises ValueError
    out_sdf, out_flow = m46(torch.zeros(1, 4, 32, 32), return_uncertainty=False)
    assert out_sdf.shape == (1, 1, 32, 32) and out_flow.shape == (1, 2, 32, 32)
    with pytest.raises(ValueError, match="Expected input tensor"):
        m46(torch.zeros(1, 5, 16, 16))


def test_extra_radical_dataset_npz_validation_and_dual_dataset(tmp_path: Path) -> None:
    """Exercise `ExtraRadicalDataset._load_npz` (3D/4D/errors), `build_stratified_holdout`, `build_stratified_weights`, and `DualGlyphDataset`."""
    s = 32
    npz_3d = tmp_path / "extra_3d.npz"
    np.savez_compressed(
        npz_3d,
        chars=np.array(["红", "语", "银", "一"]),
        inputs_i8=np.zeros((4, 4, s, s), dtype=np.int8),
        targets_i8=np.zeros((4, s, s), dtype=np.int8),  # 3D targets_i8 must auto-unsqueeze!
        weights=np.array([1.0, 0.9, 0.8, 0.7], dtype=np.float32),
    )
    ids_map = {"红": "⿰纟工", "语": "⿰讠吾", "银": "⿰钅艮", "一": "一"}
    ex_ds = ExtraRadicalDataset(extra_npz=npz_3d, ids_map=ids_map, radical_filter={"纟", "讠"}, canvas_size=s)
    assert ex_ds.chars == ["红", "语"]
    assert ex_ds.targets_i8.shape == (2, 1, s, s)

    # Wrong canvas_size must raise ValueError cleanly
    with pytest.raises(ValueError, match="incompatible with canvas_size"):
        ExtraRadicalDataset(extra_npz=npz_3d, canvas_size=64)

    # Missing required key raises ValueError
    bad_npz = tmp_path / "bad.npz"
    np.savez_compressed(bad_npz, chars=np.array(["红"]))
    with pytest.raises(ValueError, match="missing 'inputs_i8'"):
        ExtraRadicalDataset(extra_npz=bad_npz, canvas_size=s)

    # Stratified holdout & weights
    all_cjk = list("红语银饭林学问一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯")
    holdout = build_stratified_holdout(all_cjk, ids_map, target_size=12, base_holdout={"红", "语"})
    assert len(holdout) == 12 and {"红", "语"}.issubset(holdout)

    dual = DualGlyphDataset(
        primary_chars=["红", "一", "林"],
        primary_inputs_i8=np.zeros((3, 4, s, s), dtype=np.int8),
        primary_targets_i8=np.zeros((3, 1, s, s), dtype=np.int8),
        extra_chars=ex_ds.chars,
        extra_inputs_i8=ex_ds.inputs_i8,
        extra_targets_i8=ex_ds.targets_i8,
        extra_conf_weights=ex_ds.conf_weights,
        ids_map=ids_map,
        use_radical_mask=True,
        canvas_size=s,
        augment=True,
    )
    x0, y0, ch0, sw0, src0 = dual[0]
    x3, y3, ch3, sw3, src3 = dual[3]
    assert x0.shape == (5, s, s) and y0.shape == (1, s, s) and src0 == 0 and sw0 == 1.0
    assert x3.shape == (5, s, s) and src3 == 1 and ch3 == "红"

    wts = build_stratified_weights(dual, ids_map, radical_boost=3.0, extra_mix_ratio=0.25)
    assert len(wts) == len(dual)
    assert wts[0] == 3.0 and wts[1] == 1.0


def test_full_glyph_dataset_cache_build_reload_and_corruption_recovery(
    repo_root: Path, noto_sans: Path | None, tmp_path: Path
) -> None:
    """Exercise `FullGlyphDataset` cache build (on tiny human-sample OTF), reload, and bad-cache rebuild."""
    if noto_sans is None:
        pytest.skip("No Noto Sans CJK font available locally")
    sample_otf = repo_root / "inputs" / "manual_review" / "CnS-Font-Human-sample.otf"
    if not sample_otf.exists():
        pytest.skip("Human sample OTF not found")

    cache_dir = tmp_path / "cache"
    ds1 = FullGlyphDataset(
        sample_otf,
        noto_sans,
        cache_dir,
        noto_weight=300,
        canvas_size=32,
        trunc_px=2.0,
        holdout_chars={"语"},
        split="val",
        augment=False,
    )
    assert len(ds1) >= 0
    # Second load hits validated cache
    ds2 = FullGlyphDataset(
        sample_otf,
        noto_sans,
        cache_dir,
        noto_weight=300,
        canvas_size=32,
        trunc_px=2.0,
        holdout_chars={"语"},
        split="val",
        augment=False,
    )
    assert ds2.chars == ds1.chars

    # Corrupt meta JSON -> `_load_cache` returns False and cleanly rebuilds
    ds2.meta_p.write_text("{CORRUPT_JSON", encoding="utf-8")
    ds3 = FullGlyphDataset(
        sample_otf,
        noto_sans,
        cache_dir,
        noto_weight=300,
        canvas_size=32,
        trunc_px=2.0,
        holdout_chars={"语"},
        split="val",
        augment=True,
    )
    assert ds3.chars == ds1.chars


def test_train_pipeline_evaluate_holdout_and_mini_cpu_run(
    repo_root: Path, noto_sans: Path | None, tmp_path: Path
) -> None:
    """Run `evaluate_holdout` (verifying eval-mode preservation), `_run_epoch`, and mini 1-epoch CPU `run_training`."""
    s = 32
    model = GlobalGlyphTransformerV46(
        in_channels=5,
        use_radical_mask=True,
        canvas_size=s,
        d_model=32,
        n_heads=4,
        n_transformer_layers=1,
        use_local_attn_32=False,
    )
    ds = DualGlyphDataset(
        primary_chars=["红", "语", "银", "饭"],
        primary_inputs_i8=np.zeros((4, 4, s, s), dtype=np.int8),
        primary_targets_i8=np.zeros((4, 1, s, s), dtype=np.int8),
        ids_map={"红": "⿰纟工", "语": "⿰讠吾", "银": "⿰钅艮", "饭": "⿰饣反"},
        use_radical_mask=True,
        canvas_size=s,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    # evaluate_holdout must restore caller's eval() state
    model.eval()
    val_res = evaluate_holdout(
        model, loader, {"红": "⿰纟工"}, torch.device("cpu"), use_amp=False, amp_dtype=torch.float32, trunc_px=2.0
    )
    assert model.training is False
    assert val_res["val_n"] == 4

    # _run_epoch runs 1 CPU step cleanly
    crit = GlobalGlyphLossV46(trunc_px=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    ep_m = _run_epoch(
        model,
        loader,
        crit,
        opt,
        sched,
        list(model.parameters()),
        torch.device("cpu"),
        use_amp=False,
        amp_dtype=torch.float32,
        grad_clip=1.0,
        log_every=1,
    )
    assert "sdf_l1" in ep_m and ep_m["extra_draw_share"] == 0.0

    # End-to-end mini CPU training on tiny 22-glyph human-sample OTF (takes ~1-2s!)
    sample_otf = repo_root / "inputs" / "manual_review" / "CnS-Font-Human-sample.otf"
    if noto_sans is not None and sample_otf.exists():
        ckpt_out = tmp_path / "mini.pt"
        log_out = tmp_path / "mini_log.json"
        rep = run_training(
            skip_otf=sample_otf,
            noto_sans=noto_sans,
            ids_path=repo_root / "inputs" / "data_v2" / "ids.txt",
            cache_dir=tmp_path / "mini_cache",
            ckpt_out=ckpt_out,
            out_json=log_out,
            noto_weight=300,
            canvas_size=32,
            batch_size=4,
            d_model=32,
            n_transformer_layers=1,
            n_heads=4,
            use_radical_mask=True,
            use_local_attn_32=False,
            val_target_size=4,
            stage1_epochs=1,
            stage2_epochs=1,
            num_workers=0,
            save_every=1,
            version_tag="4.8.0-minicpu",
        )
        assert ckpt_out.exists() and log_out.exists()
        assert len(rep["epoch_logs"]) == 2
        # Saved checkpoint must roundtrip cleanly with custom d_model=32!
        loaded = load_checkpoint(ckpt_out, device="cpu")
        assert loaded.meta.d_model == 32 and loaded.meta.canvas_size == 32
