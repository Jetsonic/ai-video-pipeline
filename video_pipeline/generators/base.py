"""Abstract base class for all T2V generators."""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class BaseGenerator(ABC):
    name: str = "base"
    min_vram_gb: float = 0.0

    @abstractmethod
    def load(self) -> None:
        """Load model into VRAM. Called once; kept loaded between scenes."""
        ...

    @abstractmethod
    def generate(self, prompt: str, out_dir: Path, idx: int) -> list[Path]:
        """Generate frames, return sorted list of PNG paths."""
        ...

    def unload(self) -> None:
        """Release VRAM. Called only when switching models or on exit."""
        pass

    @staticmethod
    def save_frames(frames: list, fd: Path) -> list[Path]:
        """Save PIL images or numpy arrays to sequentially numbered PNGs."""
        fd.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for fi, frm in enumerate(frames):
            p = fd / f"f{fi:04d}.png"
            if isinstance(frm, np.ndarray):
                if frm.dtype != np.uint8:
                    frm = (np.clip(frm, 0.0, 1.0) * 255).astype(np.uint8)
                Image.fromarray(frm).save(str(p))
            elif isinstance(frm, torch.Tensor):
                arr = frm.cpu().float().numpy()
                if arr.max() <= 1.0:
                    arr = (arr * 255).astype(np.uint8)
                Image.fromarray(arr.astype(np.uint8)).save(str(p))
            else:
                frm.save(str(p))   # PIL Image
            paths.append(p)
        return paths
