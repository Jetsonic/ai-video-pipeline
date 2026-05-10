#!/usr/bin/env python3
"""
Build an infographic-style MP4 from a pipeline script .md file.

Pipeline:
  1. Parse storyboard scenes from script
  2. Render each scene as a styled PNG card (Pillow)
  3. Generate per-scene narration audio (Kokoro)
  4. Stitch frames + audio into MP4 (FFmpeg)

Usage:
  python make_video.py --script outputs/script_TIMESTAMP.md
  python make_video.py               # picks latest script in outputs/
"""

import re
import sys
import subprocess
import argparse
import numpy as np
import soundfile as sf
from pathlib import Path
from dataclasses import dataclass, field
from PIL import Image, ImageDraw, ImageFont
from kokoro import KPipeline

# ── video settings ────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1920, 1080
FPS = 24
PAUSE_SECONDS = 0.5          # silence gap between scenes

# ── design tokens ─────────────────────────────────────────────────────────────
BG_GRADIENT_TOP    = (15, 23, 42)      # dark navy
BG_GRADIENT_BOTTOM = (30, 41, 59)
ACCENT             = (99, 102, 241)    # indigo
ACCENT2            = (34, 211, 238)    # cyan
TEXT_PRIMARY       = (248, 250, 252)
TEXT_SECONDARY     = (148, 163, 184)
CARD_BG            = (30, 41, 59, 210)

FONT_DIR = Path("C:/Windows/Fonts")
FONT_BOLD   = str(FONT_DIR / "arialbd.ttf")
FONT_REGULAR= str(FONT_DIR / "arial.ttf")

# ── Kokoro ────────────────────────────────────────────────────────────────────
KOKORO_VOICE = "bm_george"
KOKORO_LANG  = "en-gb"
SAMPLE_RATE  = 24000

# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Scene:
    number: int
    narration: str
    onscreen: str
    visual: str = ""
    animation: str = ""


def _clean_cell(text: str) -> str:
    """Strip markdown bold/italic and extra whitespace from a table cell."""
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    return text.strip()


def parse_scenes(md_text: str) -> list[Scene]:
    """Extract scenes from storyboard markdown table."""
    scenes: list[Scene] = []

    # Find the storyboard table — locate header row with Scene #
    table_match = re.search(
        r"\|\s*Scene\s*[#\d].*?\|(.*?)(?=\n---|\n\*\*5\.|\Z)",
        md_text, re.DOTALL | re.IGNORECASE
    )
    if not table_match:
        return scenes

    table_text = table_match.group(0)
    rows = [r for r in table_text.splitlines() if r.strip().startswith("|")]

    # Skip header and separator rows
    data_rows = [r for r in rows[2:] if not re.match(r"^\s*\|[-:\s|]+\|\s*$", r)]

    for i, row in enumerate(data_rows):
        cells = [_clean_cell(c) for c in row.split("|")[1:-1]]
        if len(cells) < 2:
            continue
        # Skip empty narration rows (like Outro)
        narration = cells[1] if len(cells) > 1 else ""
        if not narration:
            continue
        scenes.append(Scene(
            number=i + 1,
            narration=narration,
            onscreen=cells[2] if len(cells) > 2 else "",
            visual=cells[3] if len(cells) > 3 else "",
            animation=cells[4] if len(cells) > 4 else "",
        ))

    return scenes


def gradient_bg(draw: ImageDraw.ImageDraw) -> None:
    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(BG_GRADIENT_TOP[0] + t * (BG_GRADIENT_BOTTOM[0] - BG_GRADIENT_TOP[0]))
        g = int(BG_GRADIENT_TOP[1] + t * (BG_GRADIENT_BOTTOM[1] - BG_GRADIENT_TOP[1]))
        b = int(BG_GRADIENT_TOP[2] + t * (BG_GRADIENT_BOTTOM[2] - BG_GRADIENT_TOP[2]))
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines, current = [], ""
    for word in words:
        test = f"{current} {word}".strip()
        if font.getlength(test) <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_scene(scene: Scene, out_path: Path) -> None:
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img)
    gradient_bg(draw)

    try:
        font_big   = ImageFont.truetype(FONT_BOLD,    72)
        font_med   = ImageFont.truetype(FONT_BOLD,    48)
        font_small = ImageFont.truetype(FONT_REGULAR, 34)
        font_scene = ImageFont.truetype(FONT_REGULAR, 28)
    except OSError:
        font_big = font_med = font_small = font_scene = ImageFont.load_default()

    # Accent bar left
    draw.rectangle([(80, 120), (90, HEIGHT - 120)], fill=ACCENT)

    # Scene number badge
    badge_text = f"SCENE {scene.number:02d}"
    draw.rounded_rectangle([(110, 120), (360, 170)], radius=8, fill=ACCENT)
    draw.text((235, 145), badge_text, font=font_scene, fill=TEXT_PRIMARY, anchor="mm")

    # On-screen headline
    headline = scene.onscreen or scene.narration[:80]
    lines = wrap_text(headline, font_big, WIDTH - 280)
    y = 220
    for line in lines[:3]:
        draw.text((120, y), line, font=font_big, fill=TEXT_PRIMARY)
        y += 85

    # Cyan divider
    draw.rectangle([(120, y + 10), (120 + 600, y + 14)], fill=ACCENT2)
    y += 50

    # Narration sub-text
    narr_lines = wrap_text(scene.narration, font_small, WIDTH - 280)
    for line in narr_lines[:6]:
        draw.text((120, y), line, font=font_small, fill=TEXT_SECONDARY)
        y += 46

    # Visual hint (bottom right corner)
    if scene.visual:
        hint = f"Visual: {scene.visual[:80]}"
        draw.text((WIDTH - 60, HEIGHT - 60), hint,
                  font=font_scene, fill=ACCENT2, anchor="rs")

    # Bottom accent bar
    draw.rectangle([(0, HEIGHT - 12), (WIDTH, HEIGHT)], fill=ACCENT)

    img.save(str(out_path), "PNG")


def generate_audio(narration: str, pipeline: KPipeline) -> np.ndarray:
    chunks = [audio for _, _, audio in pipeline(narration, voice=KOKORO_VOICE, speed=1.0)]
    if not chunks:
        return np.zeros(SAMPLE_RATE, dtype=np.float32)
    return np.concatenate(chunks)


def build_video(scenes: list[Scene], out_dir: Path, video_path: Path) -> None:
    frames_dir = out_dir / "frames"
    audio_dir  = out_dir / "audio_scenes"
    frames_dir.mkdir(exist_ok=True)
    audio_dir.mkdir(exist_ok=True)

    print("[Kokoro] Loading TTS pipeline...")
    tts = KPipeline(lang_code=KOKORO_LANG)
    silence = np.zeros(int(SAMPLE_RATE * PAUSE_SECONDS), dtype=np.float32)

    video_segments: list[Path] = []

    for scene in scenes:
        print(f"  Scene {scene.number}: rendering frame + audio...")

        # Frame
        frame_path = frames_dir / f"scene_{scene.number:03d}.png"
        render_scene(scene, frame_path)

        # Audio
        narration = scene.narration or f"Scene {scene.number}."
        audio = generate_audio(narration, tts)
        audio_with_pause = np.concatenate([audio, silence])
        audio_path = audio_dir / f"scene_{scene.number:03d}.wav"
        sf.write(str(audio_path), audio_with_pause, SAMPLE_RATE)

        # Per-scene MP4 (image looped for audio duration)
        seg_path = out_dir / f"seg_{scene.number:03d}.mp4"
        duration = len(audio_with_pause) / SAMPLE_RATE
        subprocess.run([
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(frame_path),
            "-i", str(audio_path),
            "-c:v", "libx264", "-tune", "stillimage",
            "-c:a", "aac", "-b:a", "192k",
            "-pix_fmt", "yuv420p",
            "-t", str(duration),
            str(seg_path),
        ], check=True, capture_output=True)
        video_segments.append(seg_path)

    # Concat list
    concat_list = out_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in video_segments),
        encoding="utf-8"
    )

    print(f"\n[FFmpeg] Stitching {len(video_segments)} scenes → {video_path.name}")
    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(video_path),
    ], check=True)

    print(f"[Done] Video → {video_path}")


def latest_script(out_dir: Path) -> Path:
    scripts = sorted(out_dir.glob("script_*.md"), key=lambda p: p.stat().st_mtime)
    if not scripts:
        sys.exit("No script files found in outputs/. Run run_pipeline.py first.")
    return scripts[-1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render infographic MP4 from a pipeline script .md file."
    )
    parser.add_argument("--script", "-s", metavar="FILE",
                        help="Path to script .md (default: latest in outputs/).")
    args, _ = parser.parse_known_args()

    out_dir = Path(__file__).parent / "outputs"
    script_path = Path(args.script) if args.script else latest_script(out_dir)

    print(f"[Script] {script_path.name}")
    md_text = script_path.read_text(encoding="utf-8")

    scenes = parse_scenes(md_text)
    if not scenes:
        sys.exit("No storyboard scenes found in script. Check prompt output format.")
    print(f"[Parsed] {len(scenes)} scenes\n")

    timestamp = script_path.stem.replace("script_", "")
    video_path = out_dir / f"video_{timestamp}.mp4"

    build_video(scenes, out_dir, video_path)


if __name__ == "__main__":
    main()
