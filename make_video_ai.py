#!/usr/bin/env python3
"""
AI-generated infographic video builder.

Per scene:
  1. Generate background video clip from visual prompt (local T2V model)
  2. Overlay polished text / badges / progress bar
  3. Kokoro narration audio
  4. FFmpeg: xfade transitions + optional music → final MP4

Model auto-selected by available VRAM:
  ≥16 GB → CogVideoX-2b      (best quality, 480p, 6s clips)
   ≥8 GB → AnimateDiff-Lightning (fast, 512px, 2s clips)
   ≥4 GB → ZeroScope v2      (lightweight, 576×320)
   else   → Ken Burns on SDXL image

Usage:
  python make_video_ai.py
  python make_video_ai.py --script outputs/script_X.md --music music.mp3
  python make_video_ai.py --model animatediff   # force model
"""

import re, sys, shutil, subprocess, argparse
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from kokoro import KPipeline

# ── config ────────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1920, 1080
FPS           = 24
FADE_DUR      = 0.5
PAUSE_SEC     = 0.4
MUSIC_VOL     = 0.10
SAMPLE_RATE   = 24000

C_BG_TOP  = (8, 14, 30)
C_BG_BOT  = (18, 28, 52)
C_ACCENT  = (99, 102, 241)
C_CYAN    = (34, 211, 238)
C_GOLD    = (251, 191, 36)
C_WHITE   = (248, 250, 252)
C_MUTED   = (148, 163, 184)

_FD      = Path("C:/Windows/Fonts")
F_HEAVY  = str(_FD / "arialbd.ttf")
F_REG    = str(_FD / "arial.ttf")
F_ITALIC = str(_FD / "ariali.ttf")

KOKORO_VOICE = "bm_george"
KOKORO_LANG  = "en-gb"


# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Scene:
    number: int
    narration: str
    onscreen: str
    visual: str = ""


# ── VRAM / model selection ────────────────────────────────────────────────────
def _vram_gb() -> float:
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:
        pass
    return 0.0


def pick_model(override: str | None) -> str:
    if override:
        return override
    vram = _vram_gb()
    print(f"[GPU] {vram:.1f} GB VRAM detected")
    if vram >= 8:
        return "ltxvideo"    # fastest good quality; ~30s/scene on RTX
    if vram >= 4:
        return "animatediff"
    return "kenburns"


def _save_frames(frames: list, fd: Path) -> list[Path]:
    fd.mkdir(exist_ok=True)
    paths = []
    for fi, frm in enumerate(frames):
        p = fd / f"f{fi:04d}.png"
        if isinstance(frm, np.ndarray):
            if frm.dtype != np.uint8:
                frm = (np.clip(frm, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(frm).save(str(p))
        else:
            frm.save(str(p))
        paths.append(p)
    return paths


# ── T2V generators ────────────────────────────────────────────────────────────

def _gen_wan2(prompt: str, out_dir: Path, idx: int) -> list[Path]:
    """Wan2.1-T2V-14B — SOTA open source T2V, ~22 GB bf16."""
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    pipe = WanPipeline.from_pretrained(
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        torch_dtype=torch.bfloat16,
    ).to("cuda")  # keep fully on GPU — CPU offload caused 17h runtimes
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config,
                                                         flow_shift=8.0)
    pipe.vae.enable_tiling()

    neg = ("low quality, blurry, ugly, watermark, text, distorted, "
           "overexposed, static, duplicate, extra limbs")
    result = pipe(
        prompt=prompt,
        negative_prompt=neg,
        height=480, width=832,
        num_frames=49,
        num_inference_steps=30,
        guidance_scale=5.0,
    )
    del pipe; torch.cuda.empty_cache()
    return _save_frames(result.frames[0], out_dir / f"wan_{idx:03d}")


def _gen_cogvideox5b(prompt: str, out_dir: Path, idx: int) -> list[Path]:
    """CogVideoX-5b — high quality, 480p 49 frames, ~24 GB fp16."""
    from diffusers import CogVideoXPipeline

    pipe = CogVideoXPipeline.from_pretrained(
        "THUDM/CogVideoX-5b",
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()

    neg = "low quality, blurry, watermark, text, ugly, distorted, static"
    result = pipe(
        prompt=prompt,
        negative_prompt=neg,
        num_videos_per_prompt=1,
        num_inference_steps=50,
        num_frames=49,
        guidance_scale=6.5,
    )
    del pipe; torch.cuda.empty_cache()
    return _save_frames(result.frames[0], out_dir / f"cvx5_{idx:03d}")


def _gen_ltxvideo(prompt: str, out_dir: Path, idx: int) -> list[Path]:
    """LTX-Video — fastest open T2V, ~30s/scene on RTX, ~6 GB."""
    from diffusers import LTXPipeline

    pipe = LTXPipeline.from_pretrained(
        "Lightricks/LTX-Video",
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    neg = "low quality, blurry, watermark, text, ugly, worst quality, deformed, flickering"
    result = pipe(
        prompt=prompt,
        negative_prompt=neg,
        width=768, height=432,
        num_frames=49,
        num_inference_steps=20,
        guidance_scale=3.0,
        decode_timestep=0.03,
        decode_noise_scale=0.025,
    )
    del pipe; torch.cuda.empty_cache()
    return _save_frames(result.frames[0], out_dir / f"ltx_{idx:03d}")


def _gen_wan2_fast(prompt: str, out_dir: Path, idx: int) -> list[Path]:
    """Wan2.1-T2V-1.3B — small Wan2, ~3 min/scene, ~5 GB."""
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    pipe = WanPipeline.from_pretrained(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=3.0
    )
    neg = "low quality, blurry, watermark, text, distorted, static"
    result = pipe(
        prompt=prompt,
        negative_prompt=neg,
        height=480, width=832,
        num_frames=33,
        num_inference_steps=20,
        guidance_scale=5.0,
    )
    del pipe; torch.cuda.empty_cache()
    return _save_frames(result.frames[0], out_dir / f"wan1_{idx:03d}")


def _gen_animatediff(prompt: str, out_dir: Path, idx: int) -> list[Path]:
    from diffusers import AnimateDiffPipeline, MotionAdapter, EulerDiscreteScheduler

    adapter = MotionAdapter.from_pretrained(
        "ByteDance/AnimateDiff-Lightning",
        torch_dtype=torch.float16,
    )
    pipe = AnimateDiffPipeline.from_pretrained(
        "emilianJR/epiCRealism",
        motion_adapter=adapter,
        torch_dtype=torch.float16,
    ).to("cuda")
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear"
    )
    output = pipe(
        prompt=f"cinematic, photorealistic, 4k, {prompt}",
        negative_prompt="ugly, blurry, watermark, text, low quality",
        num_frames=16, guidance_scale=1.5,
        num_inference_steps=6, height=512, width=896,
    )
    del pipe; torch.cuda.empty_cache()
    return _save_frames(output.frames[0], out_dir / f"adf_{idx:03d}")


def _gen_zeroscope(prompt: str, out_dir: Path, idx: int) -> list[Path]:
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(
        "cerspense/zeroscope_v2_576w",
        torch_dtype=torch.float16,
    ).to("cuda")
    pipe.enable_model_cpu_offload()
    result = pipe(prompt, num_inference_steps=25,
                  height=320, width=576, num_frames=24).frames[0]
    del pipe; torch.cuda.empty_cache()
    return _save_frames(result, out_dir / f"zs_{idx:03d}")


def _gen_kenburns(prompt: str, out_dir: Path, idx: int, n_frames: int = 96) -> list[Path]:
    """Stable Diffusion image + Ken Burns zoom-pan animation."""
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    pipe.enable_model_cpu_offload()

    image = pipe(
        prompt=f"cinematic, 4k, detailed, {prompt}",
        negative_prompt="ugly, blurry, watermark, text, low quality",
        height=768, width=1360,
        num_inference_steps=30,
    ).images[0]

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    img = image.resize((WIDTH + 200, HEIGHT + 200), Image.LANCZOS)
    arr = np.array(img)

    frame_paths = []
    fd = out_dir / f"kb_{idx:03d}"
    fd.mkdir(exist_ok=True)

    for fi in range(n_frames):
        t = fi / n_frames
        # slow zoom + slight pan
        zoom = 1.0 + 0.08 * t
        ox = int(50 * t)
        oy = int(30 * t)
        new_w = int(WIDTH / zoom)
        new_h = int(HEIGHT / zoom)
        cx = (arr.shape[1] - new_w) // 2 + ox
        cy = (arr.shape[0] - new_h) // 2 + oy
        crop = arr[cy:cy+new_h, cx:cx+new_w]
        frame = Image.fromarray(crop).resize((WIDTH, HEIGHT), Image.LANCZOS)
        p = fd / f"f{fi:04d}.png"
        frame.save(str(p))
        frame_paths.append(p)

    return frame_paths


GENERATORS = {
    "wan2":        _gen_wan2,
    "wan2fast":    _gen_wan2_fast,
    "cogvideox5b": _gen_cogvideox5b,
    "ltxvideo":    _gen_ltxvideo,
    "animatediff": _gen_animatediff,
    "zeroscope":   _gen_zeroscope,
    "kenburns":    _gen_kenburns,
}


# ── overlay renderer ──────────────────────────────────────────────────────────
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


def _overlay(base: Image.Image, scene: Scene, total: int,
             reveal: float = 1.0) -> Image.Image:
    """Blend overlay with text onto AI-generated background frame."""
    # Darken bottom half for legibility
    img = base.resize((WIDTH, HEIGHT), Image.LANCZOS).convert("RGB")

    # Dark vignette overlay — bottom 45%
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    grad = ImageDraw.Draw(overlay)
    for y in range(HEIGHT):
        t = max(0, (y - HEIGHT * 0.4) / (HEIGHT * 0.6))
        alpha = int(200 * t)
        grad.line([(0, y), (WIDTH, y)], fill=(0, 0, 0, alpha))

    # Top bar gradient
    for y in range(120):
        alpha = int(160 * (1 - y / 120))
        grad.line([(0, y), (WIDTH, y)], fill=(0, 0, 0, alpha))

    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    f_badge = _font(F_HEAVY, 26)
    f_head  = _font(F_HEAVY, 64)
    f_body  = _font(F_REG,   34)
    f_small = _font(F_ITALIC, 24)

    # Left accent spine
    draw.rectangle([(60, 0), (68, HEIGHT)], fill=(*C_ACCENT, 200))

    # Scene badge (top left)
    badge = f"SCENE {scene.number:02d} / {total:02d}"
    bw = int(f_badge.getlength(badge)) + 32
    draw.rounded_rectangle([(80, 18), (80 + bw, 58)], radius=6,
                            fill=(*C_ACCENT, 230))
    draw.text((80 + bw // 2, 38), badge, font=f_badge,
              fill=C_WHITE, anchor="mm")

    # Headline — bottom third
    headline = scene.onscreen or scene.narration[:80]
    h_lines  = _wrap(headline, f_head, WIDTH - 160)
    base_y   = HEIGHT - 280
    for line in h_lines[:2]:
        draw.text((90, base_y), line, font=f_head, fill=C_WHITE)
        base_y += 76

    # Cyan rule
    rule_w = int(min(700, 700 * reveal))
    draw.rectangle([(90, base_y + 6), (90 + rule_w, base_y + 12)],
                   fill=(*C_CYAN, 230))
    base_y += 28

    # Narration body (revealed)
    words   = scene.narration.split()
    visible = max(1, int(len(words) * reveal))
    partial = " ".join(words[:visible])
    b_lines = _wrap(partial, f_body, WIDTH - 160)
    for line in b_lines[:3]:
        draw.text((90, base_y), line, font=f_body, fill=(*C_MUTED, 230))
        base_y += 46

    # Progress bar
    bar_y = HEIGHT - 6
    draw.rectangle([(0, bar_y), (WIDTH, HEIGHT)], fill=(*C_ACCENT[:3], 60))
    filled = int(WIDTH * scene.number / total)
    draw.rectangle([(0, bar_y), (filled, HEIGHT)], fill=(*C_ACCENT, 255))

    return img.convert("RGB")


# ── title / end cards ─────────────────────────────────────────────────────────
def _title_card(title: str) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), C_BG_TOP)
    draw = ImageDraw.Draw(img, "RGBA")
    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(C_BG_TOP[0] + t * (C_BG_BOT[0] - C_BG_TOP[0]))
        g = int(C_BG_TOP[1] + t * (C_BG_BOT[1] - C_BG_TOP[1]))
        b = int(C_BG_TOP[2] + t * (C_BG_BOT[2] - C_BG_TOP[2]))
        draw.line([(0, y), (WIDTH, y)], fill=(r, g, b))

    # Dot grid
    for x in range(0, WIDTH, 50):
        for y in range(0, HEIGHT, 50):
            draw.ellipse([(x-1,y-1),(x+1,y+1)], fill=(255,255,255,15))

    cx, cy = WIDTH // 2, HEIGHT // 2
    draw.rectangle([(0, 0), (WIDTH, 8)], fill=C_ACCENT)

    tag_font = _font(F_HEAVY, 28)
    tw = int(tag_font.getlength("INFOGRAPHIC")) + 60
    draw.rounded_rectangle([(cx-tw//2, 38), (cx+tw//2, 82)], radius=6, fill=C_ACCENT)
    draw.text((cx, 60), "INFOGRAPHIC", font=tag_font, fill=C_WHITE, anchor="mm")

    t_font = _font(F_HEAVY, 88)
    lines  = _wrap(title, t_font, WIDTH - 300)
    y = cy - len(lines) * 100 // 2
    for line in lines:
        draw.text((cx, y), line, font=t_font, fill=C_WHITE, anchor="mm")
        y += 100

    draw.rectangle([(cx-220, y+18), (cx+220, y+24)], fill=C_CYAN)
    draw.rectangle([(0, HEIGHT-8), (WIDTH, HEIGHT)], fill=C_ACCENT)
    return img.convert("RGB")


def _end_card() -> Image.Image:
    img = _title_card("Stay Informed.\nStay Ahead.")
    draw = ImageDraw.Draw(img)
    draw.text((WIDTH//2, HEIGHT//2 + 160),
              "Like  ·  Share  ·  Subscribe",
              font=_font(F_REG, 44), fill=C_MUTED, anchor="mm")
    return img


# ── audio ─────────────────────────────────────────────────────────────────────
def _gen_audio(text: str, tts: KPipeline) -> np.ndarray:
    chunks = [a for _, _, a in tts(text, voice=KOKORO_VOICE, speed=0.95)]
    return np.concatenate(chunks) if chunks else np.zeros(SAMPLE_RATE, dtype=np.float32)


# ── scene video builder ───────────────────────────────────────────────────────
def _build_scene_mp4(
    scene: Scene, total: int, audio: np.ndarray,
    bg_frames: list[Path] | list[Image.Image],
    tmp: Path,
) -> Path:
    audio_dur    = len(audio) / SAMPLE_RATE
    total_dur    = audio_dur + PAUSE_SEC
    total_frames = int(total_dur * FPS)
    reveal_end   = int(audio_dur * FPS)

    fd = tmp / f"ov_{scene.number:03d}"
    fd.mkdir(exist_ok=True)

    n_bg = len(bg_frames)

    for fi in range(total_frames):
        # Pick background frame (loop/stretch to fill)
        bi = min(int(fi * n_bg / total_frames), n_bg - 1)
        if isinstance(bg_frames[bi], Path):
            bg = Image.open(str(bg_frames[bi]))
        else:
            bg = bg_frames[bi]

        reveal = min(fi / max(reveal_end, 1), 1.0)
        frame  = _overlay(bg, scene, total, reveal)
        frame.save(str(fd / f"f{fi:05d}.png"))

    # Audio with silence tail
    silence   = np.zeros(int(SAMPLE_RATE * PAUSE_SEC), dtype=np.float32)
    audio_out = np.concatenate([audio, silence])
    wav_path  = tmp / f"s{scene.number:03d}.wav"
    sf.write(str(wav_path), audio_out, SAMPLE_RATE)

    seg = tmp / f"seg_{scene.number:03d}.mp4"
    subprocess.run([
        "ffmpeg", "-y",
        "-framerate", str(FPS),
        "-i", str(fd / "f%05d.png"),
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-shortest",
        str(seg),
    ], check=True, capture_output=True)

    shutil.rmtree(fd)
    return seg


def _static_mp4(img: Image.Image, dur: float, tmp: Path, name: str) -> Path:
    png = tmp / f"{name}.png"
    img.save(str(png))
    wav = tmp / f"{name}.wav"
    sf.write(str(wav), np.zeros(int(SAMPLE_RATE * dur), np.float32), SAMPLE_RATE)
    out = tmp / f"{name}.mp4"
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(png),
        "-i", str(wav),
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-t", str(dur),
        str(out),
    ], check=True, capture_output=True)
    return out


# ── concat with xfade ─────────────────────────────────────────────────────────
def _dur(p: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
        capture_output=True, text=True,
    )
    return float(r.stdout.strip())


def _concat_xfade(segs: list[Path], out: Path) -> None:
    if len(segs) == 1:
        shutil.copy(segs[0], out)
        return

    inputs = []
    for s in segs:
        inputs += ["-i", str(s)]

    durs     = [_dur(s) for s in segs]
    fd       = FADE_DUR
    parts_v, parts_a = [], []

    # Normalize all inputs to 24fps so xfade timebases match
    norm_v = [f"[{i}:v]fps=24[nv{i}]" for i in range(len(segs))]
    norm_a = [f"[{i}:a]aresample=async=1[na{i}]" for i in range(len(segs))]
    parts_v.extend(norm_v)
    parts_a.extend(norm_a)

    cur_v, cur_a = "[nv0]", "[na0]"
    offset = durs[0] - fd

    for i in range(1, len(segs)):
        ov = f"[xv{i}]" if i < len(segs)-1 else "[outv]"
        oa = f"[xa{i}]" if i < len(segs)-1 else "[outa]"
        parts_v.append(f"{cur_v}[nv{i}]xfade=transition=fade:duration={fd:.3f}:offset={offset:.3f}{ov}")
        parts_a.append(f"{cur_a}[na{i}]acrossfade=d={fd:.3f}{oa}")
        cur_v  = f"[xv{i}]"
        cur_a  = f"[xa{i}]"
        offset += durs[i] - fd

    fc = ";".join(parts_v + parts_a)
    subprocess.run([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", fc,
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "15",
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out),
    ], check=True)


def _mix_music(video: Path, music: Path, out: Path) -> None:
    print(f"[FFmpeg] Mixing music at {int(MUSIC_VOL*100)}%...")
    subprocess.run([
        "ffmpeg", "-y",
        "-i", str(video),
        "-stream_loop", "-1", "-i", str(music),
        "-filter_complex",
        f"[1:a]volume={MUSIC_VOL},afade=t=out:st=0:d=4[bg];"
        f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=4[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        str(out),
    ], check=True)


# ── parser ────────────────────────────────────────────────────────────────────
def _clean(t: str) -> str:
    t = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", t)
    return t.strip()


def parse_scenes(md: str) -> tuple[str, list[Scene]]:
    # Title — any of several label formats
    title_m = re.search(
        r"(?:Video Title Suggestion|Title\s*Suggestion|Title)[:\s*]+([^\n]+)",
        md, re.IGNORECASE,
    )
    title = _clean(title_m.group(1)) if title_m else "Infographic"

    # Find the LAST markdown table with a Scene column
    # (last = canonical table appended by run_pipeline.py)
    all_tables = list(re.finditer(
        r"(\|\s*Scene[^|\n]*\|[^\n]*\n\|[-:|\s]+\|[-:|\s|]+\n(?:\|[^\n]+\n?)+)",
        md, re.IGNORECASE,
    ))
    if not all_tables:
        return title, []

    tbl_text = all_tables[-1].group(0)   # use last table
    rows = [r for r in tbl_text.splitlines() if r.strip().startswith("|")]

    # Identify column positions from header
    headers = [_clean(c).lower() for c in rows[0].split("|")[1:-1]]
    def _ci(*keywords):
        for i, h in enumerate(headers):
            if any(k in h for k in keywords):
                return i
        return -1

    narr_i   = _ci("narration")
    screen_i = _ci("onscreen", "on-screen", "screen text", "visual suggestion")
    visual_i = _ci("visual prompt", "prompt", "animation")
    if narr_i   < 0: narr_i   = min(1, len(headers)-1)
    if screen_i < 0: screen_i = min(2, len(headers)-1)
    if visual_i < 0: visual_i = screen_i

    scenes = []
    data = [r for r in rows[2:] if not re.match(r"^\s*\|[-:\s|]+\|\s*$", r)]
    for i, row in enumerate(data):
        cells = [_clean(c) for c in row.split("|")[1:-1]]
        if len(cells) <= narr_i:
            continue
        narr = cells[narr_i].strip()
        if not narr:
            continue
        scenes.append(Scene(
            number   = i + 1,
            narration= narr,
            onscreen = cells[screen_i].strip() if screen_i < len(cells) else "",
            visual   = cells[visual_i].strip() if visual_i < len(cells) else "",
        ))
    return title, scenes


def latest_script(out_dir: Path) -> Path:
    scripts = sorted(out_dir.glob("script_*.md"), key=lambda p: p.stat().st_mtime)
    if not scripts:
        sys.exit("No script files found in outputs/.")
    return scripts[-1]


# ── build ─────────────────────────────────────────────────────────────────────
def build(scenes: list[Scene], title: str, model: str,
          out_dir: Path, video_path: Path, music_path: Path | None) -> None:

    tmp = out_dir / "_tmp_ai"
    tmp.mkdir(exist_ok=True)
    gen = GENERATORS[model]

    print("[Kokoro] Loading TTS pipeline...")
    tts = KPipeline(lang_code=KOKORO_LANG)

    segments: list[Path] = []
    total = len(scenes)

    # Title card
    segments.append(_static_mp4(_title_card(title), 3.5, tmp, "title"))

    for scene in scenes:
        print(f"\n  Scene {scene.number}/{total}")
        print(f"    [T2V:{model}] Generating: {scene.visual[:60] or scene.onscreen[:60]}...")

        prompt = (
            scene.visual or scene.onscreen or scene.narration[:120]
        ) + ", cinematic, 4k, photorealistic, dynamic lighting, no text"

        bg_frames = gen(prompt, tmp, scene.number)

        print(f"    [Kokoro] Narration TTS...")
        audio = _gen_audio(scene.narration, tts)

        print(f"    [Overlay] Compositing {int((len(audio)/SAMPLE_RATE + PAUSE_SEC)*FPS)} frames...")
        seg = _build_scene_mp4(scene, total, audio, bg_frames, tmp)
        segments.append(seg)

        # Cleanup bg frames
        for p in bg_frames:
            if isinstance(p, Path) and p.exists():
                p.unlink()
        for d in tmp.glob(f"*_{scene.number:03d}"):
            if d.is_dir():
                shutil.rmtree(d)

    # End card
    segments.append(_static_mp4(_end_card(), 4.0, tmp, "end"))

    print(f"\n[FFmpeg] Compositing {len(segments)} clips with crossfades...")
    raw = tmp / "raw.mp4"
    _concat_xfade(segments, raw)

    if music_path and music_path.exists():
        _mix_music(raw, music_path, video_path)
    else:
        shutil.copy(raw, video_path)
        if music_path:
            print(f"[Music] {music_path} not found — skipped.")

    shutil.rmtree(tmp)
    print(f"\n[Done] → {video_path}")


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build AI-generated infographic video from script."
    )
    parser.add_argument("--script", "-s", metavar="FILE")
    parser.add_argument("--music",  "-m", metavar="FILE")
    parser.add_argument("--model",
                        choices=["wan2","wan2fast","cogvideox5b","ltxvideo","animatediff","zeroscope","kenburns"],
                        default=None,
                        help="Force T2V model (default: auto by VRAM).")
    args, _ = parser.parse_known_args()

    out_dir     = Path(__file__).parent / "outputs"
    script_path = Path(args.script) if args.script else latest_script(out_dir)
    music_path  = Path(args.music)  if args.music  else Path(__file__).parent / "music.mp3"

    print(f"[Script] {script_path.name}")
    md = script_path.read_text(encoding="utf-8")

    title, scenes = parse_scenes(md)
    if not scenes:
        sys.exit("No storyboard scenes found.")

    model = pick_model(args.model)
    print(f"[Model]  {model}")
    print(f"[Title]  {title}")
    print(f"[Scenes] {len(scenes)}\n")

    timestamp  = script_path.stem.replace("script_", "")
    video_path = out_dir / f"AI_video_{timestamp}.mp4"

    build(scenes, title, model, out_dir, video_path, music_path)


if __name__ == "__main__":
    main()
