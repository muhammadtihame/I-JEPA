"""Environment and reproducibility metadata capture."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_lite.utils.device import get_available_devices, select_device, supported_precisions
from jepa_lite.version import __version__


def _detect_total_memory_bytes() -> int | None:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return int(out)
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb * 1024
    except Exception:
        return None
    return None


def _detect_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _torchvision_version() -> str | None:
    try:
        import torchvision

        return str(torchvision.__version__)
    except ImportError:
        return None


def collect_environment_info(requested_device: str = "auto") -> dict[str, Any]:
    """Collect system, Python, PyTorch, device, and memory diagnostics."""
    device = select_device(requested_device)
    total_mem = _detect_total_memory_bytes()
    info: dict[str, Any] = {
        "jepa_lite_version": __version__,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": _torchvision_version(),
        "numpy_version": np.__version__,
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "system_memory_bytes": total_mem,
        "system_memory_gb": round(total_mem / (1024**3), 2) if total_mem is not None else None,
        "available_devices": get_available_devices(),
        "selected_device": str(device),
        "supported_precisions": supported_precisions(device),
        "git_commit": _detect_git_commit(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        info["cuda_device_name"] = props.name
        info["cuda_total_memory_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def save_environment_info(path: str | Path, requested_device: str = "auto") -> dict[str, Any]:
    """Write environment.json to the given path."""
    info = collect_environment_info(requested_device)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info
