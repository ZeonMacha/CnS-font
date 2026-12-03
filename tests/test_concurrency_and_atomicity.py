"""Concurrency, race-condition, atomicity, and resource-lifecycle regression tests."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cns.features.datasets import DualGlyphDataset
from cns.fonts.extractors import SkipProOutlineExtractor
from cns.geometry.types import DrawCmd
from cns.inference.predictor import SDFPredictor
from cns.inference.runner import InferencePipeline, OTFInputSource
from cns.models.checkpoint import CheckpointMeta, save_checkpoint
from cns.models.transformer_v46 import GlobalGlyphTransformerV46
from cns.pipelines.sample import parse_otf_sources
from cns.runtime.events import EventBus, LineageObserver, ManifestCollectorObserver
from cns.runtime.lineage import LineageRecord, atomic_write_path, write_json_atomic
from cns.runtime.parallel import get_mp_context


def test_write_json_atomic_concurrent_stress(tmp_path: Path) -> None:
    """16 threads writing to the same JSON path concurrently must never corrupt or raise."""
    target = tmp_path / "shared.json"
    errors: List[Exception] = []

    def _writer(tid: int) -> None:
        try:
            for step in range(25):
                write_json_atomic(target, {"tid": tid, "step": step, "payload": "x" * 128})
                data = json.loads(target.read_text(encoding="utf-8"))
                assert "tid" in data and "step" in data
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent write_json_atomic errors: {errors}"
    final = json.loads(target.read_text(encoding="utf-8"))
    assert "tid" in final
    # No leftover temp files in directory
    leftovers = [p for p in tmp_path.iterdir() if p.name != "shared.json"]
    assert leftovers == []


def test_atomic_write_path_preserves_original_on_exception(tmp_path: Path) -> None:
    """If writer raises inside `atomic_write_path`, destination stays intact and temp file is removed."""
    dest = tmp_path / "important.bin"
    dest.write_bytes(b"ORIGINAL_CONTENT")

    with pytest.raises(RuntimeError, match="simulated crash"):
        with atomic_write_path(dest) as tmp_p:
            tmp_p.write_bytes(b"PARTIAL_CORRUPT")
            raise RuntimeError("simulated crash")

    assert dest.read_bytes() == b"ORIGINAL_CONTENT"
    assert [p.name for p in tmp_path.iterdir()] == ["important.bin"]


def test_event_bus_thread_safety_and_observers(tmp_path: Path) -> None:
    """Concurrent registration and event emission on EventBus must be thread-safe."""
    collector = ManifestCollectorObserver()
    rec = LineageRecord(run_type="test", semver="4.8.0-test")
    lineage_out = tmp_path / "lineage.json"
    bus = EventBus([collector, LineageObserver(rec, lineage_out)])

    topic_hits: List[int] = []
    topic_lock = threading.Lock()

    def _on_tick(p: dict) -> None:
        with topic_lock:
            topic_hits.append(p["i"])

    bus.subscribe("tick", _on_tick)
    bus.emit_run_start({"mode": "concurrent"})

    chars = list("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸")

    def _emit_worker(idx: int) -> None:
        ch = chars[idx]
        if idx % 2 == 0:
            bus.emit_glyph_accepted(
                ch,
                {
                    "is_variant": (idx % 4 == 0),
                    "tier": "Tier3_GlobalSDF_v46(att=0)",
                    "on_curve_nodes": 20,
                    "mid_stem_nodes": 0,
                    "meta": {"dropped_speckles": 1, "repaired_phantoms": 1, "line_segs": 4},
                },
            )
        else:
            bus.emit_glyph_rejected(
                ch,
                {
                    "is_variant": False,
                    "meta": {"reasons": ["chamfer=45"], "fallback_cmds": [("moveTo", [(0.0, 0.0)])]},
                },
            )
        bus.emit("tick", {"i": idx})

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_emit_worker, range(len(chars))))

    bus.emit_run_end({"total": len(chars)})
    assert len(topic_hits) == len(chars)
    assert len(collector.manifest) == len(chars)
    assert collector.zero_mid_cnt == len(chars) // 2
    assert len(collector.needs_review_cmds) == len(chars) // 2
    assert lineage_out.exists()
    saved = json.loads(lineage_out.read_text(encoding="utf-8"))
    assert saved["summary"]["total"] == len(chars)


def test_get_mp_context_safe_with_active_threads() -> None:
    """`get_mp_context()` must avoid raw `fork` when another thread is alive and run workers cleanly."""
    ev = threading.Event()
    bg = threading.Thread(target=ev.wait, daemon=True)
    bg.start()
    try:
        ctx = get_mp_context()
        assert ctx.get_start_method() in ("forkserver", "spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
            out = list(ex.map(abs, [-3, -1, 0, 2]))
        assert out == [3, 1, 0, 2]
    finally:
        ev.set()
        bg.join(timeout=2.0)


def test_sdf_predictor_restores_eval_on_exception_and_is_thread_safe(tmp_path: Path) -> None:
    """MC-dropout exception must still restore `model.eval()`, and concurrent calls must not race."""
    tiny = GlobalGlyphTransformerV46(
        in_channels=4,
        use_radical_mask=False,
        canvas_size=32,
        d_model=32,
        n_heads=4,
        n_transformer_layers=1,
        use_local_attn_32=False,
    )
    meta = CheckpointMeta(
        arch="transformer_v46",
        in_channels=4,
        use_radical_mask=False,
        use_local_attn_32=False,
        canvas_size=32,
        d_model=32,
        n_heads=4,
        n_transformer_layers=1,
        trunc_px=2.0,
    )
    ckpt = tmp_path / "tiny_v46.pt"
    save_checkpoint(ckpt, tiny, meta)
    pred = SDFPredictor(ckpt, device="cpu")

    # Trigger deliberate shape error during mc_dropout=True
    bad_x = np.zeros((4, 16, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected input tensor"):
        pred.predict_tensors([bad_x], mc_dropout=True)

    # All dropout modules MUST be restored back to eval mode (training == False)
    assert all(not m.training for m in pred.model.modules())

    # Concurrent deterministic + MC-dropout calls must all succeed cleanly
    good_x = np.zeros((4, 32, 32), dtype=np.float32)

    def _call(i: int) -> tuple[int, tuple[int, int]]:
        sdfs, lvs = pred.predict_tensors([good_x], mc_dropout=(i % 2 == 1))
        assert lvs[0] is not None
        return i, sdfs[0].shape

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_call, range(12)))
    assert len(results) == 12
    assert all(shp == (32, 32) for _, shp in results)
    assert all(not m.training for m in pred.model.modules())


def test_skippro_extractor_thread_safety_and_idempotent_close(skip_otf: Path) -> None:
    """Shared `SkipProOutlineExtractor` handles concurrent reads safely and closes idempotently."""
    ext = SkipProOutlineExtractor(skip_otf)
    chars = list("永中大国人口木水火土日月")
    try:
        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(ext.get_cmds, chars * 3))
        assert all(len(r) > 0 for r in results)
    finally:
        ext.close()
        ext.close()  # must be idempotent


def test_parse_otf_sources_closes_opened_extractors_on_partial_failure(
    skip_otf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the 2nd `--otf_src` spec is missing, the 1st opened extractor must be closed."""
    closed_paths: List[str] = []
    orig_close = SkipProOutlineExtractor.close

    def _tracked_close(self: SkipProOutlineExtractor) -> None:
        closed_paths.append(self.otf_path)
        orig_close(self)

    monkeypatch.setattr(SkipProOutlineExtractor, "close", _tracked_close)
    missing = tmp_path / "does_not_exist.otf"
    with pytest.raises(FileNotFoundError):
        parse_otf_sources([f"ok={skip_otf}", f"bad={missing}"])

    assert str(skip_otf) in closed_paths


def test_inference_pipeline_context_manager_closes_otf_source(skip_otf: Path) -> None:
    """`InferencePipeline` context manager closes underlying `OTFInputSource`."""
    src = OTFInputSource(skip_otf)

    class _DummyPred:
        canvas_size = 32
        padding = 96.0
        trunc_px = 2.0
        in_channels = 4

        def build_base_features(self, ch: str, ref_cmds: List[DrawCmd]):
            from cns.inference.perturbations import BaseFeatures

            z = np.zeros((32, 32), dtype=np.float32)
            return BaseFeatures(ch, ref_cmds, z, z, z, z, canvas_size=32, padding=96.0, trunc_px=2.0)

        def predict_tensors(self, xs, *, mc_dropout=False):
            return [np.zeros((32, 32), dtype=np.float32) for _ in xs], [None for _ in xs]

    with InferencePipeline(source=src, predictor=_DummyPred()) as pipe:
        rep = pipe.run(["永"])
        assert rep.processed == ["永"]
    assert src.extractor._closed is True


def test_dual_dataset_multiworker_dataloader_independent_rng() -> None:
    """Multi-worker DataLoader must NOT emit identical correlated augmentations across workers."""
    n = 16
    s = 32
    chars = ["永"] * n
    # Identical base tensors across all samples so difference proves independent per-worker RNG
    base_in = np.zeros((n, 4, s, s), dtype=np.int8)
    base_in[:, 0, 8:24, 8:24] = 60
    base_in[:, 1, 8:24, 8:24] = 50
    base_tg = np.zeros((n, 1, s, s), dtype=np.int8)
    base_tg[:, 0, 8:24, 8:24] = 80

    ds = DualGlyphDataset(
        chars,
        base_in,
        base_tg,
        canvas_size=s,
        augment=True,
    )
    loader = DataLoader(ds, batch_size=4, num_workers=2, shuffle=False)
    batches = [x for x, _, _, _, _ in loader]
    all_x = torch.cat(batches, dim=0)
    # Channel 0 receives random dw in [-0.08, 0.10] -> samples across workers should have distinct means
    means = [round(float(all_x[i, 0].mean()), 6) for i in range(n)]
    assert len(set(means)) >= 8, f"Expected independent RNG across workers, got only {len(set(means))} unique values"
