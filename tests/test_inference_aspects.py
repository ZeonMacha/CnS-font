"""Tests for the first-class Inference/Sampling/Export Aspect Pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pytest
from PIL import Image

from cns.features.channels import build_deskinned_channels
from cns.geometry.types import DrawCmd
from cns.inference.aggregators import AggregatorChain, ConsensusMeanAggregator, FogStatsAggregator
from cns.inference.perturbations import (
    BaseFeatures,
    IdentityPerturbation,
    MCDropoutPerturbation,
    PerturbationChain,
    RandomJitterPerturbation,
    TranslateTTAPerturbation,
    WidthJitterPerturbation,
)
from cns.inference.predictor import SDFPredictor
from cns.inference.runner import DictInputSource, InferencePipeline, NotoInputSource
from cns.inference.sinks import BitmapSink, ContactSheetSink, NPZDumpSink, VectorizeQASink
from cns.qa.context import QAConfig
from cns.qa.gates import GlyphQAGateV46
from cns.runtime.events import EventBus


def _make_rect_cmds(x0: float = 200.0, y0: float = 100.0, x1: float = 800.0, y1: float = 700.0) -> List[DrawCmd]:
    return [
        ("moveTo", [(x0, y0)]),
        ("lineTo", [(x1, y0)]),
        ("lineTo", [(x1, y1)]),
        ("lineTo", [(x0, y1)]),
        ("closePath", []),
    ]


class _MockSDFPredictor:
    """Fast deterministic mock predictor echoing ch0 with tiny optional MC noise."""

    def __init__(self, canvas_size: int = 256, padding: float = 96.0, trunc_px: float = 16.0) -> None:
        self.canvas_size = canvas_size
        self.padding = padding
        self.trunc_px = trunc_px
        self.in_channels = 4
        self._mc_counter = 0

    def build_base_features(self, ch: str, ref_cmds: List[DrawCmd]) -> BaseFeatures:
        sl, dtu, c2, s2 = build_deskinned_channels(
            ref_cmds, canvas_size=self.canvas_size, padding=self.padding, trunc_px=self.trunc_px
        )
        return BaseFeatures(
            char=ch,
            ref_cmds=ref_cmds,
            sdf_light=sl,
            dt_skel_u=dtu,
            cos2t=c2,
            sin2t=s2,
            canvas_size=self.canvas_size,
            padding=self.padding,
            trunc_px=self.trunc_px,
        )

    def predict_tensors(
        self, xs: Sequence[np.ndarray], *, mc_dropout: bool = False
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]:
        sdfs: List[np.ndarray] = []
        lvs: List[Optional[np.ndarray]] = []
        for x in xs:
            arr = x[0].astype(np.float32).copy()
            if mc_dropout:
                self._mc_counter += 1
                arr = np.clip(arr + 0.01 * (self._mc_counter % 3 - 1), -1.0, 1.0)
            sdfs.append(arr)
            lvs.append(np.full_like(arr, -3.0))
        return sdfs, lvs


def test_perturbation_chain_and_multi_fanout_sinks_mock(tmp_path: Path) -> None:
    """Single inference pass fanning out simultaneously to Bitmap, NPZ, VectorizeQA, and ContactSheet sinks."""
    cmds = _make_rect_cmds()
    source = DictInputSource({"口": cmds})
    predictor = _MockSDFPredictor()

    pert = PerturbationChain(
        [
            IdentityPerturbation(label="base"),
            WidthJitterPerturbation(pairs=[(0.0, 40.0), (-0.02, 42.0)]),
            RandomJitterPerturbation(num_samples=2, seed=42),
            TranslateTTAPerturbation(shifts=[(1, 0), (-1, 0)]),
            MCDropoutPerturbation(num_samples=2),
        ]
    )
    agg = AggregatorChain(
        [
            ConsensusMeanAggregator(append=True, label="consensus"),
            FogStatsAggregator(trunc_px=16.0),
        ]
    )

    events: list[dict] = []
    bus = EventBus()
    bus.subscribe("glyph_evaluated", events.append)

    bmp_sink = BitmapSink(tmp_path / "bmp", ver_tag="test", size=512, fmt="bmp", binary=True)
    npz_sink = NPZDumpSink(tmp_path / "out.npz")
    vec_sink = VectorizeQASink(qa_gate=GlyphQAGateV46(cfg=QAConfig()), event_bus=bus, check_jp_diff=False)
    sheet_sink = ContactSheetSink(tmp_path / "sheets", cell_size=128, max_samples=3)

    pipe = InferencePipeline(
        source=source,
        predictor=predictor,
        perturbation=pert,
        aggregator=agg,
        sinks=[bmp_sink, npz_sink, vec_sink, sheet_sink],
    )
    rep = pipe.run(["口", "缺"])
    assert rep.processed == ["口"]
    assert rep.skipped == ["缺"]

    # 1 + 2 + 2 + 2 + 2 = 9 perturbed + 1 consensus = 10 predictions
    assert rep.per_char["口"]["n_predictions"] == 10

    # BitmapSink check: 10 512x512 binary BMPs written
    assert len(bmp_sink.saved_paths) == 10
    im0 = Image.open(bmp_sink.saved_paths[0])
    assert im0.size == (512, 512)
    arr0 = np.array(im0)
    assert set(np.unique(arr0).tolist()).issubset({0, 255})
    assert (arr0 == 0).sum() > 1000  # non-empty black ink

    # NPZDumpSink check
    d = np.load(tmp_path / "out.npz")
    assert d["sdfs"].shape == (10, 256, 256)
    assert "logvars" in d

    # VectorizeQASink + EventBus check
    assert "口" in vec_sink.outcomes
    assert len(events) == 1
    assert events[0]["char"] == "口"

    # ContactSheetSink check
    assert len(sheet_sink.saved_paths) == 1
    assert sheet_sink.saved_paths[0].exists()


def test_real_cpu_sdf_inference_multi_sink(
    tmp_path: Path, noto_sans: Path, archived_v45_ckpt: Optional[Path]
) -> None:
    """Real CPU neural forward on 1 character ('红') with archived 4.5.0 checkpoint + Noto VF."""
    if archived_v45_ckpt is None:
        pytest.skip("Archived 4.5.0 checkpoint not present locally")

    predictor = SDFPredictor(archived_v45_ckpt, device="cpu")
    source = NotoInputSource(noto_sans, language="zh-Hans", weight=300)
    bmp_sink = BitmapSink(tmp_path / "bmp", ver_tag="4.5.0", size=256, fmt="png", binary=False)
    npz_sink = NPZDumpSink(tmp_path / "real.npz")
    sheet_sink = ContactSheetSink(tmp_path / "sheets", cell_size=128)

    pipe = InferencePipeline(
        source=source,
        predictor=predictor,
        perturbation=IdentityPerturbation(),
        aggregator=FogStatsAggregator(trunc_px=predictor.trunc_px),
        sinks=[bmp_sink, npz_sink, sheet_sink],
    )
    rep = pipe.run(["红"])
    assert rep.processed == ["红"]
    assert len(bmp_sink.saved_paths) == 1
    im = np.array(Image.open(bmp_sink.saved_paths[0]))
    assert im.shape == (256, 256)
    assert (im < 128).sum() > 2000  # clear black glyph ink
    assert (im > 200).sum() > 10000  # white background
    assert (tmp_path / "real.npz").exists()
    assert len(sheet_sink.saved_paths) == 1
