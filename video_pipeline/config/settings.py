"""Typed configuration dataclasses for the entire pipeline."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class VideoConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 24
    aspect: Literal["16:9", "9:16", "1:1"] = "16:9"

    def __post_init__(self):
        if self.aspect == "9:16":
            self.width, self.height = 1080, 1920
        elif self.aspect == "1:1":
            self.width = self.height = 1080


@dataclass
class AudioConfig:
    sample_rate: int = 24000
    voice: str = "bm_george"
    lang: str = "en-gb"
    tts_speed: float = 1.0
    music_vol: float = 0.10
    fade_dur: float = 0.5
    loudness_target: float = -16.0   # LUFS EBU R128
    true_peak: float = -1.5


@dataclass
class RenderConfig:
    fade_dur: float = 0.5
    pause_sec: float = 0.4
    title_dur: float = 3.5
    end_dur: float = 4.0
    crf: int = 15
    preset: str = "slow"
    use_nvenc: bool = False          # auto-detected at runtime
    nvenc_quality: int = 18          # lower = better
    pix_fmt: str = "yuv420p"


@dataclass
class GeneratorConfig:
    model_override: str | None = None
    num_inference_steps: int = 20
    guidance_scale: float = 5.0
    num_frames: int = 49
    gen_width: int = 832
    gen_height: int = 480
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    enable_vae_tiling: bool = True
    enable_vae_slicing: bool = True
    enable_cpu_offload: bool = False  # kills speed; only for <6 GB VRAM
    enable_attention_slicing: bool = False
    keep_pipeline_loaded: bool = True  # avoid reload between scenes


@dataclass
class CacheConfig:
    enabled: bool = True
    cache_dir: Path = Path(".cache/scenes")
    manifest_file: Path = Path(".cache/manifest.json")


@dataclass
class OverlayConfig:
    font_dir: Path = Path("C:/Windows/Fonts")
    font_heavy: str = "arialbd.ttf"
    font_regular: str = "arial.ttf"
    font_italic: str = "ariali.ttf"
    vignette_strength: float = 0.45
    film_grain: bool = True
    grain_strength: float = 0.012
    progress_bar: bool = True
    lower_third: bool = True
    word_reveal: bool = True

    # Palette
    bg_top:  tuple = (8,  14, 30)
    bg_bot:  tuple = (18, 28, 52)
    accent:  tuple = (99, 102, 241)
    cyan:    tuple = (34, 211, 238)
    gold:    tuple = (251, 191, 36)
    white:   tuple = (248, 250, 252)
    muted:   tuple = (148, 163, 184)


@dataclass
class PipelineConfig:
    video:     VideoConfig     = field(default_factory=VideoConfig)
    audio:     AudioConfig     = field(default_factory=AudioConfig)
    render:    RenderConfig    = field(default_factory=RenderConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    cache:     CacheConfig     = field(default_factory=CacheConfig)
    overlay:   OverlayConfig   = field(default_factory=OverlayConfig)
    output_dir: Path = Path("outputs")
    tmp_dir:    Path = Path("outputs/_tmp_v2")
    max_retries: int = 2
    log_level: str = "INFO"


# Singleton defaults — importable directly
DEFAULT = PipelineConfig()
