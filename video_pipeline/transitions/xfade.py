"""
FFmpeg xfade transition pipeline.

Normalizes all clips to uniform fps/timebase before concatenation
to avoid the "timebase mismatch" error when mixing 24/25 fps sources.
"""

from __future__ import annotations
import logging
import subprocess
from pathlib import Path

from ..utils import ffmpeg as ff

log = logging.getLogger("transitions")

TRANSITIONS = [
    "fade", "wipeleft", "wiperight", "wipeup", "wipedown",
    "slideleft", "slideright", "circlecrop", "rectcrop",
    "dissolve", "pixelize",
]


def concat(
    segs: list[Path],
    out: Path,
    fade_dur: float = 0.5,
    transition: str = "fade",
    fps: int = 24,
    size: str = "1920x1080",
    use_nvenc: bool = False,
) -> None:
    if len(segs) == 1:
        import shutil
        shutil.copy(segs[0], out)
        return

    if transition not in TRANSITIONS:
        log.warning(f"Unknown transition '{transition}', falling back to fade")
        transition = "fade"

    # ── Step 1: Normalize all clips to uniform fps + size ────────────────────
    norm_dir = out.parent / "_norm"
    norm_dir.mkdir(parents=True, exist_ok=True)
    norm_segs: list[Path] = []
    for i, s in enumerate(segs):
        n = norm_dir / f"n{i:03d}.mp4"
        ff.normalize_clip(s, n, fps=fps, size=size)
        norm_segs.append(n)

    durs = [ff.duration(s) for s in norm_segs]

    # ── Step 2: Build xfade filter chain ─────────────────────────────────────
    inputs = []
    for s in norm_segs:
        inputs += ["-i", str(s)]

    parts_v: list[str] = []
    parts_a: list[str] = []
    cur_v, cur_a = "[0:v]", "[0:a]"
    offset = durs[0] - fade_dur

    for i in range(1, len(norm_segs)):
        ov = f"[xv{i}]" if i < len(norm_segs) - 1 else "[outv]"
        oa = f"[xa{i}]" if i < len(norm_segs) - 1 else "[outa]"
        parts_v.append(
            f"{cur_v}[{i}:v]xfade=transition={transition}:"
            f"duration={fade_dur:.3f}:offset={offset:.3f}{ov}"
        )
        parts_a.append(f"{cur_a}[{i}:a]acrossfade=d={fade_dur:.3f}{oa}")
        cur_v   = f"[xv{i}]"
        cur_a   = f"[xa{i}]"
        offset += durs[i] - fade_dur

    fc = ";".join(parts_v + parts_a)

    codec = ff.video_codec(use_nvenc)
    ff.run([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", fc,
        "-map", "[outv]", "-map", "[outa]",
        *codec,
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out),
    ], label="xfade", retries=1)
