"""
Generator registry.

Responsibilities:
  - VRAM-aware model selection
  - Singleton pipeline management (keep loaded between scenes)
  - Automatic fallback on OOM
  - Lazy load on first use
"""

from __future__ import annotations
import logging
from typing import TYPE_CHECKING

from ..utils.gpu import gpu
from .base import BaseGenerator

if TYPE_CHECKING:
    from ..config.settings import GeneratorConfig

log = logging.getLogger("gen.registry")

# Ordered by quality preference (highest first); registry selects highest that fits VRAM
_CANDIDATES = [
    ("wan2",        20.0),
    ("cogvideox5b", 16.0),
    ("ltxvideo",     6.0),
    ("wan2fast",     5.0),
    ("animatediff",  5.0),
    ("kenburns",     0.0),
]


def _build(name: str, cfg: "GeneratorConfig") -> BaseGenerator:
    if name == "wan2":
        from .wan2 import Wan2Generator
        return Wan2Generator(cfg)
    if name == "wan2fast":
        from .wan2 import Wan2FastGenerator
        return Wan2FastGenerator(cfg)
    if name == "cogvideox5b":
        from .cogvideox import CogVideoXGenerator
        return CogVideoXGenerator(cfg)
    if name == "ltxvideo":
        from .ltxvideo import LTXVideoGenerator
        return LTXVideoGenerator(cfg)
    if name == "animatediff":
        from .animatediff import AnimateDiffGenerator
        return AnimateDiffGenerator(cfg)
    if name == "kenburns":
        from .kenburns import KenBurnsGenerator
        return KenBurnsGenerator(cfg)
    raise ValueError(f"Unknown generator: {name}")


def select_model(cfg: "GeneratorConfig") -> str:
    """Pick best model for available VRAM."""
    if cfg.model_override:
        return cfg.model_override
    vram = gpu().vram_gb
    log.info(f"GPU: {gpu().name}  {vram:.1f} GB VRAM")
    for name, req in _CANDIDATES:
        if vram >= req:
            log.info(f"Auto-selected model: {name} (requires ≥{req} GB)")
            return name
    return "kenburns"


class GeneratorRegistry:
    """
    Holds the active generator singleton.
    Keeps pipeline in memory between scenes (no reload overhead).
    Call .get() to obtain the loaded generator.
    """

    def __init__(self, cfg: "GeneratorConfig"):
        self._cfg      = cfg
        self._name     = select_model(cfg)
        self._instance: BaseGenerator | None = None

    @property
    def name(self) -> str:
        return self._name

    def get(self) -> BaseGenerator:
        if self._instance is None:
            log.info(f"Initialising generator: {self._name}")
            self._instance = _build(self._name, self._cfg)
            self._instance.load()
        return self._instance

    def switch(self, name: str) -> None:
        """Unload current and load a different generator."""
        if self._instance:
            log.info(f"Unloading {self._name}")
            self._instance.unload()
            self._instance = None
        self._name = name
        log.info(f"Switched to generator: {name}")

    def unload_all(self) -> None:
        if self._instance:
            self._instance.unload()
            self._instance = None
