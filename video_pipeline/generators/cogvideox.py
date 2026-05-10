"""CogVideoX-5B generator."""

from __future__ import annotations
import logging
import torch
from pathlib import Path
from .base import BaseGenerator

log = logging.getLogger("gen.cogvx")


class CogVideoXGenerator(BaseGenerator):
    name = "cogvideox5b"
    min_vram_gb = 16.0

    def __init__(self, cfg):
        self.cfg   = cfg
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from diffusers import CogVideoXPipeline

        log.info("Loading CogVideoX-5B …")
        self._pipe = CogVideoXPipeline.from_pretrained(
            "THUDM/CogVideoX-5b",
            torch_dtype=torch.bfloat16,
        )
        self._pipe.enable_model_cpu_offload()
        if self.cfg.enable_vae_tiling:
            self._pipe.vae.enable_tiling()
        if self.cfg.enable_vae_slicing:
            self._pipe.vae.enable_slicing()
        log.info("CogVideoX-5B ready")

    def generate(self, prompt: str, out_dir: Path, idx: int) -> list[Path]:
        from .prompts import NEGATIVE
        result = self._pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            num_videos_per_prompt=1,
            num_inference_steps=50,
            num_frames=49,
            guidance_scale=6.5,
        )
        return self.save_frames(result.frames[0], out_dir / f"cvx_{idx:03d}")

    def unload(self) -> None:
        if self._pipe:
            del self._pipe
            self._pipe = None
            torch.cuda.empty_cache()
