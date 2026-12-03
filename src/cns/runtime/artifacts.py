"""Unified artifact path resolver and SemVer (`x.y.z-buildtime`) layout manager."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

from cns.config.schema import PathsConfig

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Locate project root containing `pyproject.toml` or `inputs/`."""
    cur = (start or Path(__file__).resolve()).resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / "pyproject.toml").exists() or (cand / "inputs" / "FOT-SkipPro-B.OTF").exists():
            return cand
    return Path.cwd().resolve()


def make_semver(prefix: str = "4.8.0", buildtime: Optional[str] = None) -> str:
    """Build canonical SemVer string `x.y.z-YYYYMMDDHHMM`."""
    ts = buildtime or time.strftime("%Y%m%d%H%M")
    clean = prefix.lstrip("v").strip()
    if "-" in clean:
        return clean
    parts = clean.split(".")
    while len(parts) < 3:
        parts.append("0")
    return f"{'.'.join(parts[:3])}-{ts}"


def sanitize_ps_tag(tag: str, fallback: str = "CnSFont") -> str:
    """Strip characters invalid in OpenType CFF PostScript names (e.g. dots), never returning empty."""
    cleaned = re.sub(r"[^A-Za-z0-9-]", "", tag or "")
    return cleaned or fallback


@dataclass
class ArtifactStore:
    """Single source of truth for resolving inputs, dist, artifacts, and archived releases."""

    root: Optional[Path] = None
    paths: PathsConfig = field(default_factory=PathsConfig)

    def __post_init__(self) -> None:
        self.root = find_repo_root(self.root) if self.root is None else Path(self.root).resolve()

    @classmethod
    def default(cls, root: Optional[Path] = None, paths: Optional[PathsConfig] = None) -> "ArtifactStore":
        return cls(root=find_repo_root(root), paths=paths or PathsConfig())

    def resolve(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root / p)

    # --- Raw inputs (strictly read-only boundary) ---
    @property
    def inputs_dir(self) -> Path:
        return self.resolve("inputs")

    @property
    def datasets_dir(self) -> Path:
        return self.artifacts_dir / "datasets"
    @property
    def skip_otf(self) -> Path:
        return self.resolve(self.paths.skip_otf)

    @property
    def tg_dir(self) -> Path:
        return self.resolve(self.paths.tg_dir)

    @property
    def ids_path(self) -> Path:
        return self.resolve(self.paths.ids_path)

    @property
    def policy_tsv(self) -> Path:
        return self.resolve(self.paths.policy_tsv)

    @property
    def human_sample_otf(self) -> Path:
        return self.resolve(self.paths.human_sample_otf)

    # --- Active outputs & intermediate artifacts ---
    @property
    def dist_dir(self) -> Path:
        return self.resolve(self.paths.dist_dir)

    @property
    def artifacts_dir(self) -> Path:
        return self.resolve(self.paths.artifacts_dir)

    @property
    def archive_dir(self) -> Path:
        return self.resolve(self.paths.archive_dir)

    @property
    def checkpoints_dir(self) -> Path:
        return self.artifacts_dir / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return self.artifacts_dir / "metrics"

    @property
    def analysis_dir(self) -> Path:
        return self.artifacts_dir / "analysis"

    @property
    def review_dir(self) -> Path:
        return self.artifacts_dir / "review"

    @property
    def logs_dir(self) -> Path:
        return self.artifacts_dir / "logs"

    @property
    def bmp_dir(self) -> Path:
        return self.artifacts_dir / "bmp"

    @property
    def cache_dir(self) -> Path:
        return self.artifacts_dir / "cache"

    # --- Canonical SemVer filenames ---
    def dist_font(self, semver: str, kind: str) -> Path:
        """kind in {'Full', 'Missing', 'SCVariants'}."""
        return self.dist_dir / f"CnS-SkipPro-B-{semver}-{kind}.otf"

    def checkpoint_path(self, semver: str, name: str = "zh-sdf-global") -> Path:
        return self.checkpoints_dir / f"{name}-{semver}.pt"

    def metrics_path(self, semver: str) -> Path:
        return self.metrics_dir / f"metrics-{semver}.json"

    def manifest_path(self, semver: str) -> Path:
        return self.metrics_dir / f"glyph-manifest-{semver}.json"

    def train_log_path(self, semver: str) -> Path:
        return self.metrics_dir / f"train-log-{semver}.json"

    def review_paths(self, semver: str) -> Tuple[Path, Path]:
        return (
            self.review_dir / f"needs-review-{semver}.otf",
            self.review_dir / f"needs-review-{semver}.json",
        )

    def find_release(self, tag: str) -> Tuple[Path, Path, str]:
        """Resolve `(dist_dir, metrics_dir, resolved_semver)` across active `dist/` and `archive/releases/`."""
        if self.dist_dir.exists():
            for pattern in (
                f"CnS-SkipPro-B-{tag}-Full.otf",
                f"CnS-SkipPro-B-{tag}-Missing.otf",
                f"CnS-SkipPro-B-{tag}*-Full.otf",
                f"CnS-SkipPro-B-{tag}*-Missing.otf",
            ):
                matches = sorted(self.dist_dir.glob(pattern), reverse=True)
                if matches:
                    stem = matches[0].stem
                    resolved = stem.removeprefix("CnS-SkipPro-B-").rsplit("-", 1)[0]
                    return self.dist_dir, self.metrics_dir, resolved

        arch_root = self.archive_dir / "releases"
        if arch_root.exists():
            for cand in sorted(arch_root.glob(f"{tag}*"), reverse=True):
                if cand.is_dir():
                    return cand / "dist", cand / "artifacts" / "metrics", cand.name

        raise FileNotFoundError(f"Release '{tag}' not found in {self.dist_dir} or {arch_root}")

    def find_latest_checkpoint(self) -> Optional[Path]:
        """Search active `artifacts/checkpoints/` first, then newest archived release checkpoint."""
        if self.checkpoints_dir.exists():
            active = sorted(self.checkpoints_dir.glob("zh-sdf-global-*.pt"), reverse=True)
            if active:
                return active[0]
        arch_root = self.archive_dir / "releases"
        if arch_root.exists():
            for rel_dir in sorted(arch_root.iterdir(), reverse=True):
                ckpt_dir = rel_dir / "artifacts" / "checkpoints"
                if ckpt_dir.exists():
                    found = sorted(ckpt_dir.glob("zh-sdf-global-*.pt"), reverse=True)
                    if found:
                        return found[0]
        return None
