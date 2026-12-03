"""Composable SDF aggregation stages (PassThrough, ConsensusMean, FogStats)."""

from __future__ import annotations

from typing import List, Protocol, Sequence

import numpy as np

from cns.inference.predictor import SDFPrediction
from cns.qa.gates import compute_sdf_confidence


class SDFAggregator(Protocol):
    name: str

    def aggregate(self, char: str, predictions: List[SDFPrediction]) -> List[SDFPrediction]: ...


class PassThroughAggregator:
    """Returns predictions unchanged."""

    name: str = "passthrough"

    def aggregate(self, char: str, predictions: List[SDFPrediction]) -> List[SDFPrediction]:
        return list(predictions)


class ConsensusMeanAggregator:
    """Computes pixel-wise mean SDF (and mean logvar when present) across samples.

    When `append=True` (default), keeps all individual samples and appends the consensus mean.
    When `append=False`, replaces the list with the single consensus mean prediction.
    """

    name: str = "consensus_mean"

    def __init__(self, *, append: bool = True, label: str = "sdf_consensus") -> None:
        self.append = append
        self.label = label

    def aggregate(self, char: str, predictions: List[SDFPrediction]) -> List[SDFPrediction]:
        if len(predictions) < 2:
            return list(predictions)
        mean_sdf = np.mean(np.stack([p.sdf for p in predictions], axis=0), axis=0).astype(np.float32)
        lvs = [p.logvar for p in predictions if p.logvar is not None]
        mean_lv = np.mean(np.stack(lvs, axis=0), axis=0).astype(np.float32) if lvs else None
        cons = SDFPrediction(
            sdf=mean_sdf,
            logvar=mean_lv,
            label=self.label,
            meta={"aggregator": self.name, "n_members": len(predictions)},
        )
        if self.append:
            return [*predictions, cons]
        return [cons]


class FogStatsAggregator:
    """Annotates every `SDFPrediction.meta` with SDF fog & uncertainty metrics."""

    name: str = "fog_stats"

    def __init__(self, trunc_px: float = 16.0) -> None:
        self.trunc_px = float(trunc_px)

    def aggregate(self, char: str, predictions: List[SDFPrediction]) -> List[SDFPrediction]:
        out: List[SDFPrediction] = []
        for pred in predictions:
            stats = compute_sdf_confidence(pred.sdf, pred_logvar_2d=pred.logvar, trunc_px=self.trunc_px)
            pred.meta.update(stats)
            out.append(pred)
        return out


class AggregatorChain:
    """Sequential composition of `SDFAggregator`s."""

    name: str = "aggregator_chain"

    def __init__(self, stages: Sequence[SDFAggregator]) -> None:
        self.stages: List[SDFAggregator] = list(stages)

    def aggregate(self, char: str, predictions: List[SDFPrediction]) -> List[SDFPrediction]:
        cur = list(predictions)
        for stage in self.stages:
            cur = stage.aggregate(char, cur)
        return cur
