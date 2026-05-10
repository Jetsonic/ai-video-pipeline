"""
Title card and end card generators.
Animated gradient + typography, no T2V needed.
"""

from __future__ import annotations
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _gradient_frame(W: int, H: int, top: tuple, bot: tuple, accent: tuple) -> Image.Image:
    img  = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        r = int(top[0] + t * (bot[0] - top[0]))
        g = int(top[1] + t * (bot[1] - top[1]))
        b = int(top[2] + t * (bot[2] - top[2]))
        draw.line([(0, y), (W, y)], fill=(r, g, b))
    # Accent line
    draw.rectangle([0, H // 2 + 60, W, H // 2 + 64], fill=accent)
    return img


def make_title_card(
    title: str,
    subtitle: str,
    out: Path,
    cfg,
    duration: float = 3.5,
) -> None:
    oc = cfg.overlay
    vc = cfg.video
    W, H = vc.width, vc.height
    fps  = vc.fps

    font_big = _font(str(oc.font_dir / oc.font_heavy), 72)
    font_sub = _font(str(oc.font_dir / oc.font_regular), 36)

    frame = _gradient_frame(W, H, oc.bg_top, oc.bg_bot, oc.accent)
    draw  = ImageDraw.Draw(frame)

    # Title
    bb = font_big.getbbox(title)
    tw = bb[2] - bb[0]
    tx = max(60, (W - tw) // 2)
    ty = H // 2 - 80
    draw.text((tx + 3, ty + 3), title, font=font_big, fill=(0, 0, 0, 160))
    draw.text((tx, ty), title, font=font_big, fill=oc.white)

    # Subtitle
    bb2 = font_sub.getbbox(subtitle)
    sw  = bb2[2] - bb2[0]
    sx  = max(60, (W - sw) // 2)
    draw.text((sx, ty + 100), subtitle, font=font_sub, fill=oc.muted)

    frame_path = out.parent / "title_frame.png"
    frame.save(str(frame_path))

    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(frame_path),
        "-f", "lavfi", "-i", f"anullsrc=r=24000:cl=mono",
        "-t", str(duration),
        "-vf", f"fps={fps},scale={W}:{H}",
        "-c:v", "libx264", "-crf", "15", "-preset", "fast",
        "-c:a", "aac", "-b:a", "96k",
        "-pix_fmt", "yuv420p",
        str(out),
    ], check=True, capture_output=True)


def make_end_card(out: Path, cfg, duration: float = 4.0) -> None:
    oc = cfg.overlay
    vc = cfg.video
    W, H = vc.width, vc.height
    fps  = vc.fps

    font = _font(str(oc.font_dir / oc.font_heavy), 52)
    sub  = _font(str(oc.font_dir / oc.font_regular), 28)

    frame = _gradient_frame(W, H, oc.bg_bot, oc.bg_top, oc.cyan)
    draw  = ImageDraw.Draw(frame)

    main = "Like & Subscribe"
    bb   = font.getbbox(main)
    tw   = bb[2] - bb[0]
    draw.text(((W - tw) // 2 + 2, H // 2 - 40 + 2), main, font=font, fill=(0, 0, 0))
    draw.text(((W - tw) // 2,     H // 2 - 40),      main, font=font, fill=oc.gold)

    tag  = "for more AI-powered documentaries"
    bb2  = sub.getbbox(tag)
    sw   = bb2[2] - bb2[0]
    draw.text(((W - sw) // 2, H // 2 + 40), tag, font=sub, fill=oc.muted)

    frame_path = out.parent / "end_frame.png"
    frame.save(str(frame_path))

    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(frame_path),
        "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
        "-t", str(duration),
        "-vf", f"fps={fps},scale={W}:{H}",
        "-c:v", "libx264", "-crf", "15", "-preset", "fast",
        "-c:a", "aac", "-b:a", "96k",
        "-pix_fmt", "yuv420p",
        str(out),
    ], check=True, capture_output=True)
