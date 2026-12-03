"""Safe cross-platform multiprocessing helpers avoiding multi-thread/CUDA fork deadlocks."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading


def recommended_cpu_workers(max_workers: int = 8) -> int:
    return max(1, min(os.cpu_count() or 4, max_workers))


def _cuda_is_initialized() -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not hasattr(cuda, "is_initialized"):
        return False
    try:
        return bool(cuda.is_initialized())
    except Exception:
        return False


def get_mp_context(*, prefer_fork: bool = False) -> mp.context.BaseContext:
    """Return a deadlock-safe multiprocessing context.

    Avoids raw `fork` when multiple threads exist or CUDA is initialized,
    preferring `forkserver` on POSIX and falling back to `spawn`.
    """
    if os.name == "posix":
        unsafe_to_fork = _cuda_is_initialized() or threading.active_count() > 1
        if prefer_fork and not unsafe_to_fork:
            try:
                return mp.get_context("fork")
            except ValueError:
                pass
        try:
            return mp.get_context("forkserver")
        except ValueError:
            pass
    return mp.get_context("spawn")
