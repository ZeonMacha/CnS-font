"""Cross-cutting EventBus and Observer hooks for logging, lineage, metrics, and review collection."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Protocol

from cns.runtime.lineage import LineageRecord


class RunObserver(Protocol):
    """Lifecycle observer protocol for cross-cutting instrumentation."""

    def on_run_start(self, info: Dict[str, Any]) -> None: ...
    def on_glyph_accepted(self, ch: str, payload: Dict[str, Any]) -> None: ...
    def on_glyph_rejected(self, ch: str, payload: Dict[str, Any]) -> None: ...
    def on_run_end(self, summary: Dict[str, Any]) -> None: ...


class BaseObserver:
    """No-op base class so custom observers only override hooks they care about."""

    def on_run_start(self, info: Dict[str, Any]) -> None:
        pass

    def on_glyph_accepted(self, ch: str, payload: Dict[str, Any]) -> None:
        pass

    def on_glyph_rejected(self, ch: str, payload: Dict[str, Any]) -> None:
        pass

    def on_run_end(self, summary: Dict[str, Any]) -> None:
        pass


class EventBus:
    """Thread-safe lightweight fan-out dispatcher for pipeline lifecycle events and topic callbacks."""

    def __init__(self, observers: Optional[List[RunObserver]] = None) -> None:
        self._lock = threading.RLock()
        self.observers: List[RunObserver] = list(observers or [])
        self._topics: Dict[str, List[Callable[[Dict[str, Any]], None]]] = defaultdict(list)

    def register(self, observer: RunObserver) -> None:
        with self._lock:
            self.observers.append(observer)

    def subscribe(self, topic: str, callback: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            self._topics[topic].append(callback)

    def emit(self, topic: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            callbacks = list(self._topics.get(topic, ()))
        for cb in callbacks:
            cb(payload)

    def emit_run_start(self, info: Dict[str, Any]) -> None:
        with self._lock:
            obs_list = list(self.observers)
        for obs in obs_list:
            obs.on_run_start(info)

    def emit_glyph_accepted(self, ch: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            obs_list = list(self.observers)
        for obs in obs_list:
            obs.on_glyph_accepted(ch, payload)

    def emit_glyph_rejected(self, ch: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            obs_list = list(self.observers)
        for obs in obs_list:
            obs.on_glyph_rejected(ch, payload)

    def emit_run_end(self, summary: Dict[str, Any]) -> None:
        with self._lock:
            obs_list = list(self.observers)
        for obs in obs_list:
            obs.on_run_end(summary)


class ManifestCollectorObserver(BaseObserver):
    """Collects per-glyph manifest entries, reject diagnostics, and aggregate stats."""

    def __init__(self) -> None:
        self.manifest: Dict[str, Dict[str, Any]] = {}
        self.needs_review_info: Dict[str, Dict[str, Any]] = {}
        self.needs_review_cmds: Dict[int, Any] = {}
        self.tier_counts_missing: Counter = Counter()
        self.tier_counts_variants: Counter = Counter()
        self.zero_mid_cnt: int = 0
        self.total_dropped_speckles: int = 0
        self.total_repaired_phantoms: int = 0
        self.total_snapped_segs: int = 0
        self.total_line_segs: int = 0
        self.total_reverted_contours: int = 0

    def on_glyph_accepted(self, ch: str, payload: Dict[str, Any]) -> None:
        is_variant = bool(payload.get("is_variant", False))
        tag = str(payload.get("tier", "Tier3_GlobalSDF_v46"))
        gm = dict(payload.get("meta", {}))
        gm.pop("fallback_cmds", None)

        if payload.get("mid_stem_nodes", 1) == 0:
            self.zero_mid_cnt += 1
        self.total_dropped_speckles += int(gm.get("dropped_speckles", 0))
        self.total_repaired_phantoms += int(gm.get("repaired_phantoms", 0))
        self.total_snapped_segs += int(gm.get("snapped_segs", 0))
        self.total_line_segs += int(gm.get("line_segs", 0))
        self.total_reverted_contours += int(gm.get("reverted_contours", 0))

        base_tier = tag.split("(")[0]
        if is_variant:
            self.tier_counts_variants[base_tier] += 1
        else:
            self.tier_counts_missing[base_tier] += 1

        self.manifest[ch] = {
            "codepoint": f"U+{ord(ch):04X}",
            "target_font": "SCVariants" if is_variant else "Missing",
            "tier": tag,
            "gate_passed": True,
            "on_curve_nodes": int(payload.get("on_curve_nodes", 0)),
            "mid_stem_nodes": int(payload.get("mid_stem_nodes", 0)),
            **gm,
        }

    def on_glyph_rejected(self, ch: str, payload: Dict[str, Any]) -> None:
        is_variant = bool(payload.get("is_variant", False))
        meta = dict(payload.get("meta", {}))
        fb = meta.pop("fallback_cmds", [])
        if fb:
            self.needs_review_cmds[ord(ch)] = fb
        self.needs_review_info[ch] = {
            "codepoint": f"U+{ord(ch):04X}",
            "target_font": "SCVariants" if is_variant else "Missing",
            **meta,
        }
        self.manifest[ch] = {
            "codepoint": f"U+{ord(ch):04X}",
            "target_font": "BlockedToReview",
            "intended_font": "SCVariants" if is_variant else "Missing",
            "gate_passed": False,
            **meta,
        }


class LineageObserver(BaseObserver):
    """Persists SHA-256 lineage manifest at the end of a run."""

    def __init__(self, record: LineageRecord, out_path: Path) -> None:
        self.record = record
        self.out_path = Path(out_path)

    def on_run_end(self, summary: Dict[str, Any]) -> None:
        self.record.summary = dict(summary)
        self.record.save(self.out_path)
