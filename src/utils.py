"""Small shared helpers: project paths, seeding, environment logging.

Everything here uses pathlib so the same code runs on Windows, Linux and Colab.
"""
from __future__ import annotations

import os
import platform
import random
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

# Repository root = parent of the `src/` folder. Never hard-code absolute paths.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

_TRACKED_PACKAGES = (
    "numpy", "scipy", "networkx", "gymnasium", "pyyaml", "pandas",
    "matplotlib", "torch", "torch_geometric", "tensorboard",
)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch.

    The Gymnasium env is seeded separately through ``env.reset(seed=...)``.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional in Stage 1/2
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def collect_environment_info() -> dict[str, Any]:
    """Return library versions, hardware and OS. Stored inside every results file."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {},
    }
    for pkg in _TRACKED_PACKAGES:
        try:
            info["packages"][pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info["packages"][pkg] = None
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["cuda_available"] = None
        info["gpu"] = None
    return info
