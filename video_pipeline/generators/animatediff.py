"""AnimateDiff-Lightning generator — fastest, ~15s/scene."""

from __future__ import annotations
import logging
import torch
from pathlib import Path
from .base import BaseGenerator

log = logging.getLogger("gen.adiff")


class AnimateDiffGenerator(BaseGenerator):
    name = "animatediff"
    min_vram_gb = 5.0

    def __init__(self, cfg):
        self.cfg   = cfg
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from diffusers import AnimateDiffPipeline, MotionAdapter, EulerDiscreteScheduler

        log.info("Loading AnimateDiff-Lightning …")
        adapter = MotionAdapter.from_pretrained(
            "ByteDance/AnimateDiff-Lightning",
            torch_dtype=torch.float16,
        )
        self._pipe = AnimateDiffPipeline.from_pretrained(
            "emilianJR/epiCRealism",
            motion_adapter=adapter,
            torch_dtype=torch.float16,
        ).to("cuda")
        self._pipe.scheduler = EulerDiscreteScheduler.from_config(
            self._pipe.scheduler.config,
            timestep_spacing="trailing",
            beta_schedule="linear",
        )
        log.info("AnimateDiff-Lightning ready")

    def generate(self, prompt: str, out_dir: Path, idx: int) -> list[Path]:
        output = self._pipe(
            prompt=f"cinematic, photorealistic, 4k, {prompt}",
            negative_prompt="ugly, blurry, watermark, text, low quality, static",
            num_frames=16,
            guidance_scale=1.5,
            num_inference_steps=6,
            height=512, width=896,
        )
        return self.save_frames(output.frames[0], out_dir / f"adf_{idx:03d}")

    def unload(self) -> None:
        if self._pipe:
            del self._pipe
            self._pipe = None
            torch.cuda.empty_cache()
