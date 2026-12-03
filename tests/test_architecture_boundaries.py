"""Architecture boundary guards: no legacy/scripts imports in src/cns/, pure inputs/, lazy torch."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path


def test_cns_has_zero_legacy_or_scripts_imports(repo_root: Path) -> None:
    """AST guard: `src/cns/` must never import `legacy`, `scripts`, or old `src.*`."""
    cns_root = repo_root / "src" / "cns"
    forbidden_roots = {"legacy", "scripts", "src"}
    violations: list[str] = []

    for py_path in sorted(cns_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        rel = py_path.relative_to(repo_root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in forbidden_roots:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in forbidden_roots:
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")

    assert not violations, "Forbidden imports detected in src/cns/:\n" + "\n".join(violations)


def test_inputs_dir_contains_zero_code(repo_root: Path) -> None:
    """Raw inputs directory must stay 100% pure (no Python modules or artifacts)."""
    inputs_dir = repo_root / "inputs"
    assert inputs_dir.is_dir()
    code_files = [
        p.relative_to(repo_root).as_posix()
        for p in inputs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".py", ".pyc", ".pt", ".npz", ".png"}
    ]
    assert not code_files, f"Non-raw files found inside inputs/: {code_files}"


def test_torch_free_core_packages_do_not_import_torch(repo_root: Path) -> None:
    """Core geometry, fonts, linguistics, features.channels, vectorize, qa must stay lazy/torch-free."""
    code = (
        "import sys\n"
        "import cns.config, cns.runtime, cns.geometry, cns.fonts, cns.linguistics, "
        "cns.features.channels, cns.vectorize, cns.qa\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
