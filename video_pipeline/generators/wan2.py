"""Wan2.1 generators — 14B (quality) and 1.3B (speed)."""

from __future__ import annotations
import logging
import torch
from pathlib import Path
from .base import BaseGenerator

log = logging.getLogger("gen.wan2")


class Wan2Generator(BaseGenerator):
    name = "wan2"
    min_vram_gb = 20.0

    def __init__(self, cfg):
        self.cfg  = cfg
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from diffusers import WanPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

        log.info("Loading Wan2.1-14B …")
        dtype = torch.bfloat16 if self.cfg.dtype == "bfloat16" else torch.float16
        self._pipe = WanPipeline.from_pretrained(
            "Wan-AI/Wan2.1-T2V-14B-Diffusers",
            torch_dtype=dtype,
        ).to("cuda")
        self._pipe.scheduler = UniPCMultistepScheduler.from_config(
            self._pipe.scheduler.config, flow_shift=8.0
        )
        if self.cfg.enable_vae_tiling:
            self._pipe.vae.enable_tiling()
        log.info("Wan2.1-14B ready")

    def generate(self, prompt: str, out_dir: Path, idx: int) -> list[Path]:
        from .prompts import NEGATIVE
        result = self._pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            height=self.cfg.gen_height,
            width=self.cfg.gen_width,
            num_frames=self.cfg.num_frames,
            num_inference_steps=self.cfg.num_inference_steps,
            guidance_scale=self.cfg.guidance_scale,
        )
        return self.save_frames(result.frames[0], out_dir / f"wan14_{idx:03d}")

    def unload(self) -> None:
        if self._pipe:
            del self._pipe
            self._pipe = None
            torch.cuda.empty_cache()


class Wan2FastGenerator(BaseGenerator):
    name = "wan2fast"
    min_vram_gb = 5.0

    def __init__(self, cfg):
        self.cfg  = cfg
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from diffusers import WanPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

        log.info("Loading Wan2.1-1.3B …")
        dtype = torch.bfloat16 if self.cfg.dtype == "bfloat16" else torch.float16
        self._pipe = WanPipeline.from_pretrained(
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            torch_dtype=dtype,
        ).to("cuda")
        self._pipe.scheduler = UniPCMultistepScheduler.from_config(
            self._pipe.scheduler.config, flow_shift=3.0
        )
        if self.cfg.enable_vae_tiling:
            self._pipe.vae.enable_tiling()
        log.info("Wan2.1-1.3B ready")

    def generate(self, prompt: str, out_dir: Path, idx: int) -> list[Path]:
        from .prompts import NEGATIVE
        result = self._pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            height=self.cfg.gen_height,
            width=self.cfg.gen_width,
            num_frames=min(self.cfg.num_frames, 33),
            num_inference_steps=self.cfg.num_inference_steps,
            guidance_scale=self.cfg.guidance_scale,
        )
        return self.save_frames(result.frames[0], out_dir / f"wan1_{idx:03d}")

    def unload(self) -> None:
        if self._pipe:
            del self._pipe
            self._pipe = None
            torch.cuda.empty_cache()
