"""Declarative InferencePipeline: InputSource -> Perturbations -> SDFPredictor -> Aggregator -> Multi-fanout Sinks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence

from cns.fonts.extractors import SansLightExtractor, SkipProOutlineExtractor
from cns.geometry.types import DrawCmd
from cns.inference.aggregators import PassThroughAggregator, SDFAggregator
from cns.inference.perturbations import IdentityPerturbation, Perturbation, PerturbedInput
from cns.inference.predictor import PredictorProtocol, SDFPrediction
from cns.inference.sinks import PostSDFSink


class InputSource(Protocol):
    """Provides 1000-UPEM reference outline commands for a requested character."""

    def get_ref_cmds(self, char: str) -> List[DrawCmd]: ...

    def close(self) -> None: ...


class NotoInputSource:
    """HarfBuzz Noto Sans CJK input source."""

    def __init__(
        self,
        noto_sans_path: str | Path,
        *,
        language: str = "zh-Hans",
        weight: Optional[int] = None,
        unioned: bool = False,
    ) -> None:
        self.extractor = SansLightExtractor(noto_sans_path, language=language, weight=weight)
        self.language = language
        self.unioned = unioned

    def get_ref_cmds(self, char: str) -> List[DrawCmd]:
        return self.extractor.get_cmds(char, unioned=self.unioned, language=self.language)

    def close(self) -> None:
        return None


class OTFInputSource:
    """Direct CFF OTF/TTF input source."""

    def __init__(self, otf_path: str | Path) -> None:
        self.extractor = SkipProOutlineExtractor(otf_path)

    def get_ref_cmds(self, char: str) -> List[DrawCmd]:
        return self.extractor.get_cmds(char)

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self) -> "OTFInputSource":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class DictInputSource:
    """In-memory dictionary input source (useful for tests or pre-extracted glyph caches)."""

    def __init__(self, cmds_map: Dict[str, List[DrawCmd]]) -> None:
        self.cmds_map = cmds_map

    def get_ref_cmds(self, char: str) -> List[DrawCmd]:
        return list(self.cmds_map.get(char, []))

    def close(self) -> None:
        return None


@dataclass
class PipelineRunReport:
    processed: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    per_char: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    sink_summaries: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class InferencePipeline:
    """Single-pass declarative inference orchestrator fanning out to multiple `PostSDFSink`s."""

    def __init__(
        self,
        *,
        source: InputSource,
        predictor: PredictorProtocol,
        perturbation: Optional[Perturbation] = None,
        aggregator: Optional[SDFAggregator] = None,
        sinks: Sequence[PostSDFSink] = (),
    ) -> None:
        self.source = source
        self.predictor = predictor
        self.perturbation: Perturbation = perturbation or IdentityPerturbation()
        self.aggregator: SDFAggregator = aggregator or PassThroughAggregator()
        self.sinks: List[PostSDFSink] = list(sinks)

    def run_char(
        self,
        char: str,
        *,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        ref_cmds = self.source.get_ref_cmds(char)
        if not ref_cmds:
            return None

        base = self.predictor.build_base_features(char, ref_cmds)
        perturbed: List[PerturbedInput] = self.perturbation.generate(base)
        if not perturbed:
            return None

        # Group deterministic vs MC-dropout batches while preserving original order
        det_idx = [i for i, p in enumerate(perturbed) if not p.mc_dropout]
        mc_idx = [i for i, p in enumerate(perturbed) if p.mc_dropout]

        preds: List[Optional[SDFPrediction]] = [None] * len(perturbed)

        if det_idx:
            det_sdfs, det_lvs = self.predictor.predict_tensors(
                [perturbed[i].tensor for i in det_idx], mc_dropout=False
            )
            for idx, sdf_arr, lv_arr in zip(det_idx, det_sdfs, det_lvs):
                p_in = perturbed[idx]
                if p_in.untransform_sdf is not None:
                    sdf_arr = p_in.untransform_sdf(sdf_arr)
                if lv_arr is not None and p_in.untransform_logvar is not None:
                    lv_arr = p_in.untransform_logvar(lv_arr)
                preds[idx] = SDFPrediction(sdf=sdf_arr, logvar=lv_arr, label=p_in.label, meta=dict(p_in.meta))

        if mc_idx:
            mc_sdfs, mc_lvs = self.predictor.predict_tensors(
                [perturbed[i].tensor for i in mc_idx], mc_dropout=True
            )
            for idx, sdf_arr, lv_arr in zip(mc_idx, mc_sdfs, mc_lvs):
                p_in = perturbed[idx]
                if p_in.untransform_sdf is not None:
                    sdf_arr = p_in.untransform_sdf(sdf_arr)
                if lv_arr is not None and p_in.untransform_logvar is not None:
                    lv_arr = p_in.untransform_logvar(lv_arr)
                preds[idx] = SDFPrediction(sdf=sdf_arr, logvar=lv_arr, label=p_in.label, meta=dict(p_in.meta))

        ordered_preds: List[SDFPrediction] = [p for p in preds if p is not None]
        aggregated = self.aggregator.aggregate(char, ordered_preds)

        ctx: Dict[str, Any] = {
            "canvas_size": self.predictor.canvas_size,
            "padding": self.predictor.padding,
            "trunc_px": self.predictor.trunc_px,
            **(extra_context or {}),
        }

        sink_outputs: Dict[str, Any] = {}
        for sink in self.sinks:
            sink_outputs[sink.name] = sink.consume(char, ref_cmds, aggregated, ctx)

        return {
            "char": char,
            "n_predictions": len(aggregated),
            "sinks": sink_outputs,
        }

    def close(self) -> None:
        self.source.close()

    def __enter__(self) -> "InferencePipeline":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def run(
        self,
        chars: Iterable[str],
        *,
        per_char_context: Optional[Dict[str, Dict[str, Any]]] = None,
        close_source: bool = False,
    ) -> PipelineRunReport:
        report = PipelineRunReport()
        ctx_map = per_char_context or {}
        try:
            for ch in chars:
                res = self.run_char(ch, extra_context=ctx_map.get(ch))
                if res is None:
                    report.skipped.append(ch)
                else:
                    report.processed.append(ch)
                    report.per_char[ch] = res
            for sink in self.sinks:
                report.sink_summaries[sink.name] = sink.finalize()
        finally:
            if close_source:
                self.close()
        return report
