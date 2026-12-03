"""Candidate consensus scoring, selection, and radical-family instability summarization."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from cns.geometry.raster import rasterize_cmds
from cns.geometry.types import BBox, DrawCmd
from cns.linguistics.ids import classify_ids_radical_group
from cns.qa.context import GlyphContext, QAResult, ScoreBreakdown
from cns.qa.gates import GlyphQAGateV46
from cns.vectorize.single_pass import VecParams, cmds_to_polylines, polylines_to_cmds


class ScorerStage(Protocol):
    name: str

    def score(self, ctx: GlyphContext) -> ScoreBreakdown: ...


@dataclass
class CandidateItem:
    source: str
    cmds: List[DrawCmd]
    sdf_2d: Optional[np.ndarray] = None
    logvar_2d: Optional[np.ndarray] = None
    qa: Optional[QAResult] = None


@dataclass
class SelectionOutcome:
    char: str
    selected_source: str
    gate_passed: bool
    score: float
    selected_cmds: List[DrawCmd]
    selected_sdf: Optional[np.ndarray]
    instability_var: float
    mean_pairwise_iou: float
    candidates: List[Dict[str, object]] = field(default_factory=list)


def compute_consensus_and_instability(
    masks: Sequence[np.ndarray],
) -> Tuple[List[float], float, float]:
    """Compute per-candidate majority-vote consensus IoU and pairwise IoU variance."""
    n = len(masks)
    if n == 0:
        return [], 0.0, 1.0
    if n == 1:
        return [1.0], 0.0, 1.0

    stack = np.stack([m.astype(np.uint8) for m in masks], axis=0)
    thresh = (n + 1) // 2
    consensus = stack.sum(axis=0) >= thresh

    cons_ious: List[float] = []
    for i in range(n):
        mi = stack[i] > 0
        inter = float((mi & consensus).sum())
        union = float((mi | consensus).sum())
        cons_ious.append(inter / max(union, 1.0))

    pair_ious: List[float] = []
    for i in range(n):
        mi = stack[i] > 0
        for j in range(i + 1, n):
            mj = stack[j] > 0
            inter = float((mi & mj).sum())
            union = float((mi | mj).sum())
            pair_ious.append(inter / max(union, 1.0))

    if pair_ious:
        arr = np.array(pair_ious, dtype=np.float64)
        return cons_ious, float(np.var(arr)), float(np.mean(arr))
    return cons_ious, 0.0, 1.0


def select_best_candidate(
    ch: str,
    ref_sc_cmds: List[DrawCmd],
    candidates: List[CandidateItem],
    qa_gate: GlyphQAGateV46,
    *,
    exempt_boxes: Optional[Sequence[BBox]] = None,
    check_jp_diff: bool = True,
    revec_otf_candidates: bool = False,
    vec_params: Optional[VecParams] = None,
) -> SelectionOutcome:
    """Rank and select the best candidate via consensus IoU + `GlyphQAGateV46`."""
    pool: List[CandidateItem] = list(candidates)
    if revec_otf_candidates:
        for c in list(candidates):
            if c.sdf_2d is None and c.cmds:
                polys = cmds_to_polylines(c.cmds, step=1.5)
                if polys:
                    re_cmds, _ = polylines_to_cmds(polys, vec_params)
                    if re_cmds:
                        pool.append(CandidateItem(source=f"{c.source}_revec46", cmds=re_cmds))

    if not pool:
        return SelectionOutcome(
            char=ch,
            selected_source="none",
            gate_passed=False,
            score=-100.0,
            selected_cmds=[],
            selected_sdf=None,
            instability_var=0.0,
            mean_pairwise_iou=0.0,
            candidates=[],
        )

    masks = [rasterize_cmds(c.cmds, canvas_size=256, padding=96.0) for c in pool]
    cons_ious, instab_var, mean_pw_iou = compute_consensus_and_instability(masks)

    scored: List[Tuple[CandidateItem, QAResult]] = []
    cand_records: List[Dict[str, object]] = []
    for item, c_iou in zip(pool, cons_ious):
        qa = qa_gate.evaluate(
            item.cmds,
            ch,
            ref_sc_cmds,
            sdf_2d=item.sdf_2d,
            pred_logvar_2d=item.logvar_2d,
            consensus_iou=c_iou,
            exempt_boxes=exempt_boxes,
            check_jp_diff=check_jp_diff,
            repair_phantoms=True,
        )
        item.qa = qa
        scored.append((item, qa))
        cand_records.append(
            {
                "source": item.source,
                "passed": qa.passed,
                "score": qa.score,
                "hard_reasons": qa.hard_reasons,
                "repaired_phantoms": qa.repaired_phantoms,
                "metrics": qa.metrics,
            }
        )

    passing = [(it, qa) for it, qa in scored if qa.passed]
    ranked = sorted(passing if passing else scored, key=lambda t: t[1].score, reverse=True)
    best_item, best_qa = ranked[0]

    return SelectionOutcome(
        char=ch,
        selected_source=best_item.source,
        gate_passed=best_qa.passed,
        score=best_qa.score,
        selected_cmds=best_qa.repaired_cmds,
        selected_sdf=best_item.sdf_2d,
        instability_var=round(instab_var, 5),
        mean_pairwise_iou=round(mean_pw_iou, 4),
        candidates=cand_records,
    )


def summarize_instability_by_radical(
    outcomes: Sequence[SelectionOutcome],
    ids_map: Dict[str, str],
) -> Dict[str, Dict[str, float]]:
    """Aggregate pass rate, score, instability variance, and pairwise IoU by IDS radical family."""
    groups: Dict[str, List[SelectionOutcome]] = defaultdict(list)
    for oc in outcomes:
        grp = classify_ids_radical_group(oc.char, ids_map)
        groups[grp].append(oc)

    summary: Dict[str, Dict[str, float]] = {}
    for grp, items in sorted(groups.items()):
        n = len(items)
        n_pass = sum(1 for x in items if x.gate_passed)
        summary[grp] = {
            "n": n,
            "pass_rate": round(n_pass / max(n, 1), 4),
            "mean_score": round(float(np.mean([x.score for x in items])), 2),
            "mean_instability_var": round(float(np.mean([x.instability_var for x in items])), 5),
            "mean_pairwise_iou": round(float(np.mean([x.mean_pairwise_iou for x in items])), 4),
        }
    return summary
