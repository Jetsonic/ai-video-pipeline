"""Kokoro TTS wrapper — singleton pipeline, per-scene generation."""

from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger("audio.tts")

_PIPELINE = None


def _get_pipeline(lang: str):
    global _PIPELINE
    if _PIPELINE is None:
        from kokoro import KPipeline
        log.info("Loading Kokoro TTS …")
        _PIPELINE = KPipeline(lang_code=lang)
        log.info("Kokoro TTS ready")
    return _PIPELINE


def synthesize(text: str, out_path: Path, cfg) -> float:
    """
    Synthesize narration, write WAV, return duration in seconds.
    Returns 0.0 if text is empty.
    """
    if not text.strip():
        return 0.0

    pipe   = _get_pipeline(cfg.audio.lang)
    chunks = [a for _, _, a in pipe(text, voice=cfg.audio.voice, speed=cfg.audio.tts_speed)]
    if not chunks:
        log.warning("TTS produced no audio")
        return 0.0

    audio = np.concatenate(chunks)
    sf.write(str(out_path), audio, samplerate=cfg.audio.sample_rate)
    duration = len(audio) / cfg.audio.sample_rate
    log.debug(f"TTS → {out_path.name}  ({duration:.1f}s)")
    return duration
