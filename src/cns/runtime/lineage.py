"""SHA-256 artifact lineage helpers and atomic JSON persistence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_sha(repo_root: Path) -> Optional[str]:
    """Return short HEAD SHA if `repo_root` is a git repository, else None."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or None
    except Exception:
        return None


def git_metadata(repo_root: Path) -> Dict[str, Any]:
    """Return concise git provenance dict (`commit`, `branch`, `dirty_files`)."""
    info: Dict[str, Any] = {}
    for key, cmd in (
        ("commit", ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"]),
        ("branch", ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"]),
        ("dirty_files", ["git", "-C", str(repo_root), "status", "--porcelain"]),
    ):
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
            info[key] = len(out.splitlines()) if key == "dirty_files" else out
        except Exception:
            continue
    return info


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2) -> Path:
    """Write UTF-8 JSON atomically via temp file rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")
    tmp.replace(path)
    return path


@dataclass
class FileDigest:
    path: str
    sha256: str
    size_bytes: int

    @classmethod
    def from_path(cls, path: Path, *, root: Optional[Path] = None) -> "FileDigest":
        p = Path(path).resolve()
        rel = p.relative_to(root.resolve()).as_posix() if root and p.is_relative_to(root.resolve()) else str(p)
        return cls(path=rel, sha256=sha256_file(p), size_bytes=p.stat().st_size)


@dataclass
class LineageRecord:
    """Structured provenance record emitted by pipelines."""

    run_type: str
    semver: str
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    git_commit: Optional[str] = None
    inputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    outputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)

    def add_input(self, key: str, path: Path, *, root: Optional[Path] = None) -> None:
        if Path(path).exists():
            self.inputs[key] = asdict(FileDigest.from_path(path, root=root))

    def add_output(self, key: str, path: Path, *, root: Optional[Path] = None) -> None:
        if Path(path).exists():
            self.outputs[key] = asdict(FileDigest.from_path(path, root=root))

    def save(self, path: Path) -> Path:
        return write_json_atomic(path, asdict(self))
