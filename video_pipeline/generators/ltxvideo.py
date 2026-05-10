"""LTX-Video generator — fastest open T2V, ~30s/scene."""

from __future__ import annotations
import logging
import torch
from pathlib import Path
from .base import BaseGenerator

log = logging.getLogger("gen.ltx")


class LTXVideoGenerator(BaseGenerator):
    name = "ltxvideo"
    min_vram_gb = 6.0

    def __init__(self, cfg):
        self.cfg   = cfg
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from diffusers import LTXPipeline

        log.info("Loading LTX-Video …")
        dtype = torch.bfloat16 if self.cfg.dtype == "bfloat16" else torch.float16
        self._pipe = LTXPipeline.from_pretrained(
            "Lightricks/LTX-Video",
            torch_dtype=dtype,
        ).to("cuda")
        if self.cfg.enable_attention_slicing:
            self._pipe.enable_attention_slicing()
        log.info("LTX-Video ready")

    def generate(self, prompt: str, out_dir: Path, idx: int) -> list[Path]:
        from .prompts import NEGATIVE
        result = self._pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            width=768, height=432,
            num_frames=self.cfg.num_frames,
            num_inference_steps=self.cfg.num_inference_steps,
            guidance_scale=3.0,
            decode_timestep=0.03,
            decode_noise_scale=0.025,
        )
        return self.save_frames(result.frames[0], out_dir / f"ltx_{idx:03d}")

    def unload(self) -> None:
        if self._pipe:
            del self._pipe
            self._pipe = None
            torch.cuda.empty_cache()
