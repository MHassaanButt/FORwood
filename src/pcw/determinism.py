"""Seeds and deterministic kernels in one place.

Every entry point of the rebuild (scripts/reproduce.py) calls setup() before any model is built.
PYTHONHASHSEED must be set before the interpreter starts (scripts/reproduce.sh exports it); setup only
checks it. With PCW_STRICT_DETERMINISM=1 a torch operation without a deterministic kernel raises
instead of warning (the rebuild sets it; pcw.seqmodel reads the same variable at import).
"""
from __future__ import annotations

import os
import random

import numpy as np

STRICT_ENV = "PCW_STRICT_DETERMINISM"
CUBLAS = ":4096:8"


def strict() -> bool:
    return os.environ.get(STRICT_ENV) == "1"


def setup(seed: int = 0, threads: int | None = None) -> dict:
    """Seed python, numpy and torch, select deterministic torch kernels, and return what was set.
    threads fixes the torch intra op threads (None keeps the default)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS)
    random.seed(seed)
    np.random.seed(seed)
    out = {"seed": seed, "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
           "cublas": os.environ["CUBLAS_WORKSPACE_CONFIG"], "strict": strict()}
    try:
        import torch
    except ImportError:  # the CPU only parts run without torch
        return out
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=not strict())
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if threads:
        torch.set_num_threads(int(threads))
    out.update(torch=torch.__version__, cuda=torch.version.cuda,
               threads=torch.get_num_threads(),
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    return out
