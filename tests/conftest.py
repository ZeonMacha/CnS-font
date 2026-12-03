"""Shared pytest fixtures for CnS regression suite."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest

from cns.fonts.discovery import resolve_noto_sans
from cns.runtime.artifacts import ArtifactStore


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ArtifactStore().root


@pytest.fixture(scope="session")
def store(repo_root: Path) -> ArtifactStore:
    return ArtifactStore(repo_root)


@pytest.fixture(scope="session")
def skip_otf(store: ArtifactStore) -> Path:
    p = store.skip_otf
    if not p.exists():
        pytest.skip(f"Missing base OTF: {p}")
    return p


@pytest.fixture(scope="session")
def noto_sans() -> Path:
    p = resolve_noto_sans()
    if p is None or not p.exists():
        pytest.skip("No local Noto Sans CJK font found")
    return p


@pytest.fixture(scope="session")
def archived_v45_ckpt(repo_root: Path) -> Optional[Path]:
    p = (
        repo_root
        / "archive"
        / "releases"
        / "4.5.0-202611250054"
        / "artifacts"
        / "checkpoints"
        / "zh-sdf-global-4.5.0-202611242259.pt"
    )
    return p if p.exists() else None


@pytest.fixture(scope="session")
def dist_48_fonts(store: ArtifactStore) -> dict[str, Path]:
    ver = "4.8.0-202612020238"
    paths = {
        "full": store.dist_font(ver, "Full"),
        "missing": store.dist_font(ver, "Missing"),
        "variants": store.dist_font(ver, "SCVariants"),
    }
    if not all(p.exists() for p in paths.values()):
        pytest.skip("4.8.0 dist OTF deliverables not present")
    return paths
