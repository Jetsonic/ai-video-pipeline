#!/usr/bin/env python3
"""
Release-ready infographic video builder.

Features:
  - Animated title card + end card
  - Per-scene fade-in text animation (multi-frame)
  - Crossfade transitions between scenes
  - Progress bar
  - Optional background music (place music.mp3 next to this script)
  - 1080p H.264, AAC audio, YouTube-ready encode

Usage:
  python make_video_final.py
  python make_video_final.py --script outputs/script_20260506_164436.md
  python make_video_final.py --music bg_music.mp3
"""

import re
import sys
import shutil
import subprocess
import argparse
import numpy as np
import soundfile as sf
from pathlib import Path
from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from kokoro import KPipeline

# ── output ────────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1920, 1080
FPS           = 24
FADE_FRAMES   = 12          # 0.5s crossfade
PAUSE_SEC     = 0.4
MUSIC_VOL     = 0.10        # background music volume (10%)
SAMPLE_RATE   = 24000

# ── palette ───────────────────────────────────────────────────────────────────
C_BG_TOP    = (10, 17, 35)
C_BG_BOT    = (22, 33, 56)
C_ACCENT    = (99, 102, 241)    # indigo
C_CYAN      = (34, 211, 238)
C_GOLD      = (251, 191, 36)
C_WHITE     = (248, 250, 252)
C_MUTED     = (148, 163, 184)
C_CARD      = (255, 255, 255, 18)

# ── fonts ─────────────────────────────────────────────────────────────────────
_FD = Path("C:/Windows/Fonts")
F_HEAVY  = str(_FD / "arialbd.ttf")
F_REG    = str(_FD / "arial.ttf")
F_ITALIC = str(_FD / "ariali.ttf")

# ── Kokoro ────────────────────────────────────────────────────────────────────
KOKORO_VOICE = "bm_george"
KOKORO_LANG  = "en-gb"


# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Scene:
    number: int
    narration: str
    onscreen: str
    visual: str = ""


# ── helpers ───────────────────────────────────────────────────────────────────
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        if font.getlength(test) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _gradient(draw: ImageDraw.ImageDraw) -> None:
    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(C_BG_TOP[0] + t * (C_BG_BOT[0] - C_BG_TOP[0]))
        g = int(C_BG_TOP[1] + t * (C_BG_BOT[1] - C_BG_TOP[1]))
        b = int(C_BG_TOP[2] + t * (C_BG_BOT[2] - C_BG_TOP[2]))
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))


def _dot_grid(img: Image.Image) -> None:
    """Subtle dot-grid texture overlay."""
    draw = ImageDraw.Draw(img, "RGBA")
    for x in range(0, WIDTH, 40):
        for y in range(0, HEIGHT, 40):
            draw.ellipse([(x-1, y-1), (x+1, y+1)], fill=(255, 255, 255, 12))


def _glow_rect(draw: ImageDraw.ImageDraw, xy: tuple, color: tuple, radius: int = 12) -> None:
    x0, y0, x1, y1 = xy
    # soft shadow
    for i in range(6, 0, -1):
        alpha = int(40 * (1 - i / 6))
        draw.rounded_rectangle(
            [(x0-i, y0-i), (x1+i, y1+i)],
            radius=radius + i, fill=(*color[:3], alpha)
        )
    draw.rounded_rectangle([(x0, y0), (x1, y1)], radius=radius, fill=color)


def _progress_bar(draw: ImageDraw.ImageDraw, current: int, total: int) -> None:
    bar_h = 5
    y = HEIGHT - bar_h
    draw.rectangle([(0, y), (WIDTH, HEIGHT)], fill=(255, 255, 255, 25))
    filled = int(WIDTH * current / total)
    draw.rectangle([(0, y), (filled, HEIGHT)], fill=C_ACCENT)


# ── frame renderers ───────────────────────────────────────────────────────────
def render_title_card(title: str, subtitle: str = "") -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img, "RGBA")
    _gradient(draw)
    _dot_grid(img)
    draw = ImageDraw.Draw(img)

    # Large decorative circle (background glow)
    cx, cy = WIDTH // 2, HEIGHT // 2
    for r in range(300, 0, -20):
        alpha = int(8 * (1 - r / 300))
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)],
                     outline=(*C_ACCENT, alpha), width=1)

    # Accent top bar
    draw.rectangle([(0, 0), (WIDTH, 8)], fill=C_ACCENT)

    # Channel tag
    tag_font = _font(F_HEAVY, 28)
    draw.rounded_rectangle([(cx - 120, 40), (cx + 120, 85)], radius=6, fill=C_ACCENT)
    draw.text((cx, 62), "INFOGRAPHIC", font=tag_font, fill=C_WHITE, anchor="mm")

    # Title
    t_font = _font(F_HEAVY, 96)
    lines = _wrap(title, t_font, WIDTH - 300)
    y = cy - (len(lines) * 110) // 2
    for line in lines:
        draw.text((cx, y), line, font=t_font, fill=C_WHITE, anchor="mm")
        y += 110

    # Cyan underline
    draw.rectangle([(cx - 200, y + 10), (cx + 200, y + 16)], fill=C_CYAN)

    # Subtitle
    if subtitle:
        sub_font = _font(F_REG, 40)
        draw.text((cx, y + 50), subtitle, font=sub_font, fill=C_MUTED, anchor="mm")

    # Bottom bar
    draw.rectangle([(0, HEIGHT - 8), (WIDTH, HEIGHT)], fill=C_ACCENT)
    return img


def render_scene_frame(
    scene: Scene,
    total: int,
    text_reveal: float = 1.0,   # 0.0 → 1.0 for animation
) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img, "RGBA")
    _gradient(draw)
    _dot_grid(img)
    draw = ImageDraw.Draw(img)

    f_badge  = _font(F_HEAVY,  26)
    f_head   = _font(F_HEAVY,  68)
    f_body   = _font(F_REG,    36)
    f_visual = _font(F_ITALIC, 26)

    # Left accent spine
    draw.rectangle([(72, 100), (80, HEIGHT - 100)], fill=C_ACCENT)

    # Scene badge
    badge = f"SCENE {scene.number:02d} / {total:02d}"
    _glow_rect(draw, (100, 100, 380, 148), C_ACCENT, radius=8)
    draw.text((240, 124), badge, font=f_badge, fill=C_WHITE, anchor="mm")

    # Headline (on-screen text)
    headline = scene.onscreen or scene.narration[:90]
    h_lines  = _wrap(headline, f_head, WIDTH - 280)
    y = 190
    for line in h_lines[:3]:
        draw.text((100, y), line, font=f_head, fill=C_WHITE)
        y += 82

    # Cyan rule
    rule_w = min(800, int(800 * text_reveal))
    draw.rectangle([(100, y + 12), (100 + rule_w, y + 18)], fill=C_CYAN)
    y += 52

    # Body narration — reveal word by word
    narr_words = scene.narration.split()
    visible    = max(1, int(len(narr_words) * text_reveal))
    partial    = " ".join(narr_words[:visible])
    b_lines    = _wrap(partial, f_body, WIDTH - 280)
    for line in b_lines[:8]:
        draw.text((100, y), line, font=f_body, fill=C_MUTED)
        y += 50

    # Visual hint pill (bottom left)
    if scene.visual:
        hint = f"  {scene.visual[:90]}  "
        hw   = int(f_visual.getlength(hint))
        _glow_rect(draw, (80, HEIGHT - 100), (80 + hw, HEIGHT - 65),
                   (*C_CYAN[:3], 30), radius=8)
        draw.text((90, HEIGHT - 82), hint, font=f_visual, fill=C_CYAN)

    # Progress bar
    _progress_bar(draw, scene.number, total)
    return img


def render_end_card(cta: str = "Like · Share · Subscribe") -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img, "RGBA")
    _gradient(draw)
    _dot_grid(img)
    draw = ImageDraw.Draw(img)

    cx, cy = WIDTH // 2, HEIGHT // 2

    draw.rectangle([(0, 0), (WIDTH, 8)], fill=C_GOLD)

    _glow_rect(draw, (cx - 140, cy - 160, cx + 140, cy - 100), C_GOLD, radius=10)
    draw.text((cx, cy - 130), "THANK YOU", font=_font(F_HEAVY, 32),
              fill=(10, 17, 35), anchor="mm")

    draw.text((cx, cy - 30), "Stay Informed.", font=_font(F_HEAVY, 86),
              fill=C_WHITE, anchor="mm")
    draw.text((cx, cy + 70), "Stay Ahead.", font=_font(F_HEAVY, 86),
              fill=C_CYAN, anchor="mm")

    draw.rectangle([(cx - 220, cy + 155), (cx + 220, cy + 161)], fill=C_ACCENT)
    draw.text((cx, cy + 200), cta, font=_font(F_REG, 42), fill=C_MUTED, anchor="mm")

    draw.rectangle([(0, HEIGHT - 8), (WIDTH, HEIGHT)], fill=C_GOLD)
    return img


# ── fade helpers ──────────────────────────────────────────────────────────────
def _fade_frames(img_a: Image.Image, img_b: Image.Image, n: int) -> list[Image.Image]:
    arr_a = np.array(img_a, dtype=np.float32)
    arr_b = np.array(img_b, dtype=np.float32)
    frames = []
    for i in range(n):
        t = i / n
        blended = (arr_a * (1 - t) + arr_b * t).astype(np.uint8)
        frames.append(Image.fromarray(blended))
    return frames


def _black() -> Image.Image:
    return Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))


# ── audio ─────────────────────────────────────────────────────────────────────
def _gen_audio(text: str, tts: KPipeline) -> np.ndarray:
    chunks = [a for _, _, a in tts(text, voice=KOKORO_VOICE, speed=0.95)]
    return np.concatenate(chunks) if chunks else np.zeros(SAMPLE_RATE, dtype=np.float32)


# ── scene video builder ───────────────────────────────────────────────────────
def _write_scene_video(
    scene: Scene,
    total: int,
    audio: np.ndarray,
    tmp_dir: Path,
    tts: KPipeline,
) -> Path:
    audio_dur  = len(audio) / SAMPLE_RATE
    total_dur  = audio_dur + PAUSE_SEC
    total_frames = int(total_dur * FPS)
    reveal_end   = int(audio_dur * FPS)

    frames_dir = tmp_dir / f"s{scene.number:03d}_frames"
    frames_dir.mkdir(exist_ok=True)

    for f in range(total_frames):
        t = min(f / max(reveal_end, 1), 1.0)
        frame = render_scene_frame(scene, total, text_reveal=t)
        frame.save(str(frames_dir / f"f{f:05d}.png"))

    # Write audio
    silence = np.zeros(int(SAMPLE_RATE * PAUSE_SEC), dtype=np.float32)
    audio_full = np.concatenate([audio, silence])
    wav_path = tmp_dir / f"s{scene.number:03d}.wav"
    sf.write(str(wav_path), audio_full, SAMPLE_RATE)

    seg_path = tmp_dir / f"seg_{scene.number:03d}.mp4"
    subprocess.run([
        "ffmpeg", "-y",
        "-framerate", str(FPS),
        "-i", str(frames_dir / "f%05d.png"),
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-shortest",
        str(seg_path),
    ], check=True, capture_output=True)

    shutil.rmtree(frames_dir)
    return seg_path


def _static_clip(img: Image.Image, dur: float, tmp_dir: Path, name: str) -> Path:
    png = tmp_dir / f"{name}.png"
    img.save(str(png))
    silence = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    wav = tmp_dir / f"{name}.wav"
    sf.write(str(wav), silence, SAMPLE_RATE)
    out = tmp_dir / f"{name}.mp4"
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(png),
        "-i", str(wav),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-t", str(dur),
        str(out),
    ], check=True, capture_output=True)
    return out


# ── transitions via ffmpeg xfade ─────────────────────────────────────────────
def _concat_with_xfade(segments: list[Path], out_path: Path) -> None:
    """Chain segments with xfade crossfade transitions."""
    if len(segments) == 1:
        shutil.copy(segments[0], out_path)
        return

    # Build ffmpeg filter graph for N clips with xfade
    inputs = []
    for s in segments:
        inputs += ["-i", str(s)]

    # Get durations
    def _dur(p: Path) -> float:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            capture_output=True, text=True
        )
        return float(r.stdout.strip())

    durs = [_dur(s) for s in segments]
    fade_dur = FADE_FRAMES / FPS

    # Build filter_complex
    n = len(segments)
    fv, fa = [], []
    # label inputs
    for i in range(n):
        fv.append(f"[{i}:v]")
        fa.append(f"[{i}:a]")

    filter_parts = []
    cur_v, cur_a = fv[0], fa[0]
    offset = durs[0] - fade_dur

    for i in range(1, n):
        out_v = f"[xv{i}]" if i < n - 1 else "[outv]"
        out_a = f"[xa{i}]" if i < n - 1 else "[outa]"
        filter_parts.append(
            f"{cur_v}{fv[i]}xfade=transition=fade:duration={fade_dur:.3f}:offset={offset:.3f}{out_v}"
        )
        filter_parts.append(
            f"{cur_a}{fa[i]}acrossfade=d={fade_dur:.3f}{out_a}"
        )
        cur_v = f"[xv{i}]"
        cur_a = f"[xa{i}]"
        offset += durs[i] - fade_dur

    filter_complex = ";".join(filter_parts)

    cmd = ["ffmpeg", "-y"] + inputs + [
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def _mix_music(video: Path, music: Path, out: Path) -> None:
    print(f"[FFmpeg] Mixing background music at {int(MUSIC_VOL*100)}% volume...")
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(video),
        "-stream_loop", "-1", "-i", str(music),
        "-filter_complex",
        f"[1:a]volume={MUSIC_VOL},afade=t=out:st=0:d=3[bg];"
        f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=3[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        str(out),
    ], check=True)


# ── parser ────────────────────────────────────────────────────────────────────
def _clean(text: str) -> str:
    return re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text).strip()


def parse_scenes(md_text: str) -> tuple[str, list[Scene]]:
    # Extract video title from script
    title_m = re.search(r"\*{0,2}Title\*{0,2}[:\s]+(.+)", md_text, re.IGNORECASE)
    title = title_m.group(1).strip().strip("*") if title_m else "Infographic"

    # Find storyboard table
    tbl = re.search(
        r"\|\s*Scene\s*[#\d].*?\|(.*?)(?=\n---|\n\*\*5\.|\Z)",
        md_text, re.DOTALL | re.IGNORECASE
    )
    if not tbl:
        return title, []

    rows = [r for r in tbl.group(0).splitlines() if r.strip().startswith("|")]
    data = [r for r in rows[2:] if not re.match(r"^\s*\|[-:\s|]+\|\s*$", r)]

    scenes = []
    for i, row in enumerate(data):
        cells = [_clean(c) for c in row.split("|")[1:-1]]
        narr = cells[1] if len(cells) > 1 else ""
        if not narr:
            continue
        scenes.append(Scene(
            number=i + 1,
            narration=narr,
            onscreen=cells[2] if len(cells) > 2 else "",
            visual=cells[3] if len(cells) > 3 else "",
        ))
    return title, scenes


# ── main build ────────────────────────────────────────────────────────────────
def build(scenes: list[Scene], title: str, out_dir: Path,
          video_path: Path, music_path: Path | None) -> None:

    tmp = out_dir / "_tmp_build"
    tmp.mkdir(exist_ok=True)

    print("[Kokoro] Loading TTS pipeline...")
    tts = KPipeline(lang_code=KOKORO_LANG)

    segments: list[Path] = []

    # Title card (3.5s)
    print("[Title card]")
    segments.append(_static_clip(render_title_card(title), 3.5, tmp, "title"))

    # Scenes
    total = len(scenes)
    for scene in scenes:
        print(f"  Scene {scene.number}/{total}: TTS + frames...")
        audio = _gen_audio(scene.narration, tts)
        seg   = _write_scene_video(scene, total, audio, tmp, tts)
        segments.append(seg)

    # End card (4s)
    print("[End card]")
    segments.append(_static_clip(render_end_card(), 4.0, tmp, "end"))

    # Concat with crossfades
    print(f"\n[FFmpeg] Compositing {len(segments)} clips with crossfades...")
    raw_out = tmp / "raw_final.mp4"
    _concat_with_xfade(segments, raw_out)

    # Mix music if provided
    if music_path and music_path.exists():
        _mix_music(raw_out, music_path, video_path)
    else:
        shutil.copy(raw_out, video_path)
        if music_path:
            print(f"[Music] File not found: {music_path} — skipped.")

    shutil.rmtree(tmp)
    print(f"\n[Done] → {video_path}")


def latest_script(out_dir: Path) -> Path:
    scripts = sorted(out_dir.glob("script_*.md"), key=lambda p: p.stat().st_mtime)
    if not scripts:
        sys.exit("No script files found in outputs/. Run run_pipeline.py first.")
    return scripts[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build release-ready infographic video.")
    parser.add_argument("--script", "-s", metavar="FILE",
                        help="Script .md path (default: latest in outputs/).")
    parser.add_argument("--music", "-m", metavar="FILE",
                        help="Optional background music MP3/WAV.")
    args, _ = parser.parse_known_args()

    out_dir     = Path(__file__).parent / "outputs"
    script_path = Path(args.script) if args.script else latest_script(out_dir)
    music_path  = Path(args.music) if args.music else Path(__file__).parent / "music.mp3"

    print(f"[Script] {script_path.name}")
    md_text = script_path.read_text(encoding="utf-8")

    title, scenes = parse_scenes(md_text)
    if not scenes:
        sys.exit("No storyboard scenes found.")
    print(f"[Title]  {title}")
    print(f"[Parsed] {len(scenes)} scenes\n")

    timestamp  = script_path.stem.replace("script_", "")
    video_path = out_dir / f"FINAL_video_{timestamp}.mp4"

    build(scenes, title, out_dir, video_path, music_path)


if __name__ == "__main__":
    main()
