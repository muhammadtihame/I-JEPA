"""Hardware device and precision selection utilities."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch


def get_available_devices() -> list[str]:
    """Return available PyTorch accelerator devices in priority order."""
    devices: list[str] = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    devices.append("cpu")
    return devices


def select_device(requested: str = "auto") -> torch.device:
    """Resolve a requested device string into a torch.device.

    Raises RuntimeError if an explicitly requested accelerator is unavailable.
    """
    req = requested.lower().strip()
    if req == "auto":
        return torch.device(get_available_devices()[0])
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{requested}' is unavailable (CUDA not available). "
                f"Available devices: {get_available_devices()}"
            )
        return torch.device(req)
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError(
                "Requested device 'mps' is unavailable on this machine. "
                f"Available devices: {get_available_devices()}"
            )
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(
        f"Unsupported device '{requested}'. Expected 'auto', 'cpu', 'mps', or 'cuda[:idx]'."
    )


def supported_precisions(device: torch.device) -> list[str]:
    """Report supported floating-point precisions for the given device."""
    modes = ["fp32"]
    if device.type == "cuda":
        modes.append("fp16")
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            modes.append("bf16")
    elif device.type == "mps":
        modes.append("fp16")
    elif device.type == "cpu":
        # PyTorch CPU supports bfloat16 autocast on modern builds
        modes.append("bf16")
    return modes


def resolve_precision(precision: str, device: torch.device) -> torch.dtype | None:
    """Map a precision name to an autocast dtype, or None for FP32."""
    p = precision.lower().strip()
    if p == "fp32":
        return None
    if p not in supported_precisions(device):
        raise RuntimeError(
            f"Precision '{precision}' is not supported on device '{device.type}'. "
            f"Supported: {supported_precisions(device)}"
        )
    if p == "fp16":
        return torch.float16
    if p == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unknown precision '{precision}'")


def autocast_context(device: torch.device, precision: str) -> Any:
    """Return a context manager enabling mixed precision when requested."""
    dtype = resolve_precision(precision, device)
    if dtype is None:
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def create_grad_scaler(device: torch.device, precision: str) -> torch.amp.GradScaler | None:
    """Create a GradScaler only for CUDA FP16 training."""
    if device.type == "cuda" and precision.lower().strip() == "fp16":
        return torch.amp.GradScaler("cuda")
    return None


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous accelerator queues before timing."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()
