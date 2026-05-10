"""Ken Burns fallback — SDXL image + animated zoom/pan, no VRAM required."""

from __future__ import annotations
import logging
import math
import subprocess
import torch
from pathlib import Path
from PIL import Image
from .base import BaseGenerator

log = logging.getLogger("gen.kenburns")


class KenBurnsGenerator(BaseGenerator):
    name = "kenburns"
    min_vram_gb = 0.0

    def __init__(self, cfg):
        self.cfg   = cfg
        self._pipe = None   # SDXL — optional; fallback to gradient if OOM

    def load(self) -> None:
        if self._pipe is not None:
            return
        try:
            from diffusers import StableDiffusionXLPipeline
            log.info("Loading SDXL for Ken Burns …")
            dtype = torch.float16
            self._pipe = StableDiffusionXLPipeline.from_pretrained(
                "stabilityai/stable-diffusion-xl-base-1.0",
                torch_dtype=dtype,
                use_safetensors=True,
                variant="fp16",
            ).to("cuda")
            self._pipe.enable_attention_slicing()
            log.info("SDXL ready")
        except Exception as e:
            log.warning(f"SDXL unavailable ({e}); using gradient fallback")
            self._pipe = None

    def _gen_image(self, prompt: str, w: int, h: int) -> Image.Image:
        if self._pipe is not None:
            result = self._pipe(
                prompt=f"cinematic still, {prompt}",
                negative_prompt="text, watermark, blurry",
                width=w, height=h,
                num_inference_steps=30,
                guidance_scale=7.5,
            )
            return result.images[0]
        # Gradient fallback
        from PIL import ImageDraw
        img = Image.new("RGB", (w, h))
        draw = ImageDraw.Draw(img)
        for y in range(h):
            t = y / h
            r = int(8  + t * (18 - 8))
            g = int(14 + t * (28 - 14))
            b = int(30 + t * (52 - 30))
            draw.line([(0, y), (w, y)], fill=(r, g, b))
        return img

    def generate(self, prompt: str, out_dir: Path, idx: int) -> list[Path]:
        W, H   = self.cfg.gen_width, self.cfg.gen_height
        frames = self.cfg.num_frames
        img    = self._gen_image(prompt, W, H)

        img_path = out_dir / f"kb_{idx:03d}_src.png"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(img_path))

        out_dir_frames = out_dir / f"kb_{idx:03d}"
        out_dir_frames.mkdir(parents=True, exist_ok=True)

        # Ken Burns via ffmpeg zoompan
        subprocess.run([
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(img_path),
            "-vf", (
                f"zoompan=z='min(zoom+0.0008,1.3)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":d={frames}:s={W}x{H}:fps={self.cfg.gen_width // 36}"
            ),
            "-t", str(frames / 24),
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-crf", "15",
            str(out_dir_frames / "video.mp4"),
        ], check=True, capture_output=True)

        # Extract frames
        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(out_dir_frames / "video.mp4"),
            str(out_dir_frames / "f%04d.png"),
        ], check=True, capture_output=True)

        return sorted(out_dir_frames.glob("f*.png"))

    def unload(self) -> None:
        if self._pipe:
            del self._pipe
            self._pipe = None
            torch.cuda.empty_cache()
