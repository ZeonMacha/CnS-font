"""End-to-end CLI, thin-script compatibility, and GPU-guarded training tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest
import torch


def test_cli_stats_runs_cleanly(repo_root: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "cns", "stats"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert "4.8.0-202612020238" in data


def test_cli_train_human_dry_run(repo_root: Path, tmp_path: Path) -> None:
    tag = "4.9.0-drytest"
    proc = subprocess.run(
        [sys.executable, "-m", "cns", "train-human", "--dry_run", "--tag", tag],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["status"] == "planned"
        assert data["sample"]["n_cjk"] == 81
    finally:
        launch = repo_root / "artifacts" / "metrics" / f"train-launch-{tag}.json"
        if launch.exists():
            launch.unlink()


def test_cli_bmp_and_legacy_wrapper_real_cpu(
    repo_root: Path, tmp_path: Path, archived_v45_ckpt: Optional[Path]
) -> None:
    """Verify both `cns bmp` and thin wrapper `scripts/analysis/v46_select.py --direct_bmp` on CPU."""
    if archived_v45_ckpt is None:
        pytest.skip("Archived 4.5.0 checkpoint not present locally")

    out_cns = tmp_path / "cns_bmp"
    npz_out = tmp_path / "cns_dump.npz"
    sheet_out = tmp_path / "cns_sheets"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cns",
            "bmp",
            "--ckpt",
            str(archived_v45_ckpt),
            "--chars",
            "红",
            "--out_dir",
            str(out_cns),
            "--dump_npz",
            str(npz_out),
            "--contact_sheet_dir",
            str(sheet_out),
            "--version",
            "4.5.0",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert len(list(out_cns.glob("红_4.5.0_*.png"))) == 1
    assert npz_out.exists()
    assert len(list(sheet_out.glob("*红*sheet.png"))) == 1

    # Backward-compatible thin wrapper check
    out_wrap = tmp_path / "wrap_bmp"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "analysis" / "v46_select.py"),
            "--direct_bmp",
            "--ckpt",
            str(archived_v45_ckpt),
            "--chars",
            "语",
            "--bmp_dir",
            str(out_wrap),
            "--bmp_ext",
            "bmp",
            "--bmp_binary",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"stdout={proc2.stdout}\nstderr={proc2.stderr}"
    assert len(list(out_wrap.glob("语_*.bmp"))) == 1


def test_cli_compare_releases(repo_root: Path, tmp_path: Path) -> None:
    out_png = tmp_path / "compare_46_48.png"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cns",
            "compare",
            "--a",
            "4.6.0-202611270944",
            "--b",
            "4.8.0-202612020238",
            "--out_png",
            str(out_png),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_png.exists() and out_png.stat().st_size > 10_000


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA GPU (skipped on local CPU-only environment)",
)
def test_gpu_vram_and_stage1_gradient_flow() -> None:
    """GPU-only training VRAM & Stage-1 gradient flow verification."""
    from cns.pipelines.train import test_vram

    res = test_vram(canvas_size=256, batch_size=4, use_radical_mask=True, use_local_attn_32=True)
    assert res["stage1_grad_norm"] > 0.0
    assert res["peak_mb"] > 0.0
