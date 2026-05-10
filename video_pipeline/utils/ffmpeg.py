"""FFmpeg utilities: probe, run with logging, codec selection."""

from __future__ import annotations
import json
import subprocess
import logging
from pathlib import Path

log = logging.getLogger("ffmpeg")


def probe(path: Path) -> dict:
    """Return ffprobe JSON for a media file."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr}")
    return json.loads(r.stdout)


def duration(path: Path) -> float:
    info = probe(path)
    return float(info["format"]["duration"])


def run(cmd: list[str], label: str = "", retries: int = 1) -> None:
    """Run ffmpeg command with logging and retry."""
    log.debug(f"[{label}] " + " ".join(cmd))
    for attempt in range(1, retries + 2):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return
        log.warning(f"[{label}] attempt {attempt} failed:\n{r.stderr[-800:]}")
    raise subprocess.CalledProcessError(r.returncode, cmd, r.stderr)


def video_codec(use_nvenc: bool) -> list[str]:
    """Return ffmpeg video codec args."""
    if use_nvenc:
        return ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "18"]
    return ["-c:v", "libx264", "-preset", "slow", "-crf", "15"]


def normalize_clip(src: Path, dst: Path, fps: int = 24, size: str = "1920x1080") -> None:
    """Re-encode clip to uniform fps/size/timebase for xfade compatibility."""
    run([
        "ffmpeg", "-y", "-i", str(src),
        "-vf", f"fps={fps},scale={size}:flags=lanczos",
        "-r", str(fps),
        "-c:v", "libx264", "-crf", "15", "-preset", "fast",
        "-c:a", "aac", "-ar", "24000", "-ac", "1",
        "-pix_fmt", "yuv420p",
        str(dst),
    ], label="normalize", retries=1)
