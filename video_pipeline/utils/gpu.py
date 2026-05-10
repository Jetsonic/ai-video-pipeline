"""GPU detection and capability reporting."""

from __future__ import annotations
import torch
from dataclasses import dataclass


@dataclass
class GPUInfo:
    available: bool
    name: str
    vram_gb: float
    compute_major: int
    compute_minor: int
    supports_bf16: bool
    supports_fp16: bool

    @property
    def dtype_str(self) -> str:
        return "bfloat16" if self.supports_bf16 else "float16"

    @property
    def torch_dtype(self):
        return torch.bfloat16 if self.supports_bf16 else torch.float16


def detect() -> GPUInfo:
    if not torch.cuda.is_available():
        return GPUInfo(False, "CPU", 0.0, 0, 0, False, False)

    props = torch.cuda.get_device_properties(0)
    major, minor = props.major, props.minor
    vram = props.total_memory / 1e9

    # bf16 requires Ampere (sm_80) or newer
    supports_bf16 = (major, minor) >= (8, 0)
    supports_fp16 = (major, minor) >= (7, 0)

    return GPUInfo(
        available=True,
        name=props.name,
        vram_gb=round(vram, 1),
        compute_major=major,
        compute_minor=minor,
        supports_bf16=supports_bf16,
        supports_fp16=supports_fp16,
    )


def has_nvenc() -> bool:
    """Check if ffmpeg has NVENC support."""
    import subprocess
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10
        )
        return "h264_nvenc" in r.stdout
    except Exception:
        return False


_GPU: GPUInfo | None = None


def gpu() -> GPUInfo:
    global _GPU
    if _GPU is None:
        _GPU = detect()
    return _GPU
