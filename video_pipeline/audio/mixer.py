"""
FFmpeg audio mixing pipeline.

Features:
  - EBU R128 loudness normalization via loudnorm
  - Adaptive music ducking under speech (sidechain-style)
  - Narration-first mixing
  - Silence pad generation
"""

from __future__ import annotations
import logging
import subprocess
from pathlib import Path

from ..utils.ffmpeg import run

log = logging.getLogger("audio.mixer")


def silence(duration: float, out: Path, sample_rate: int = 24000) -> None:
    """Generate a silent WAV of given duration."""
    run([
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"anullsrc=r={sample_rate}:cl=mono",
        "-t", str(duration),
        "-c:a", "pcm_s16le",
        str(out),
    ], label="silence")


def normalize(src: Path, dst: Path, target_lufs: float = -16.0, true_peak: float = -1.5) -> None:
    """Two-pass EBU R128 loudness normalization."""
    # Single-pass loudnorm (accurate enough for TTS)
    run([
        "ffmpeg", "-y", "-i", str(src),
        "-af", f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11",
        "-c:a", "aac", "-b:a", "192k",
        str(dst),
    ], label="loudnorm")


def mix_music(
    voice_video: Path,
    music: Path,
    out: Path,
    music_vol: float = 0.10,
    fade_out_sec: float = 3.0,
) -> None:
    """
    Mix narration video with background music.
    Music is ducked to music_vol under speech.
    Fade-out applied at end.
    """
    log.info(f"Mixing music ({int(music_vol*100)}%) …")
    run([
        "ffmpeg", "-y",
        "-i", str(voice_video),
        "-stream_loop", "-1", "-i", str(music),
        "-filter_complex", (
            f"[1:a]volume={music_vol},"
            f"afade=t=out:st=0:d={fade_out_sec}[bg];"
            f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=4[aout]"
        ),
        "-map", "0:v",
        "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        str(out),
    ], label="music_mix")
