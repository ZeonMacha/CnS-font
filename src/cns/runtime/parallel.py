"""Safe cross-platform multiprocessing helpers (fork on POSIX, spawn on Windows)."""

from __future__ import annotations

import multiprocessing as mp
import os


def recommended_cpu_workers(max_workers: int = 8) -> int:
    return max(1, min(os.cpu_count() or 4, max_workers))


def get_mp_context() -> mp.context.BaseContext:
    if os.name == "posix":
        try:
            return mp.get_context("fork")
        except ValueError:
            pass
    return mp.get_context("spawn")
