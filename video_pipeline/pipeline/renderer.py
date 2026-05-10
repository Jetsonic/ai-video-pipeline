"""
Scene renderer.

Per scene:
  1. Build enhanced T2V prompt
  2. Check cache → generate if miss
  3. Composite overlays
  4. TTS narration
  5. Encode scene MP4 (frames + audio)
"""

from __future__ import annotations
import logging
import subprocess
from pathlib import Path

from ..generators.prompts import build as build_prompt, infer_motion, infer_category
from ..cache.scene_cache import SceneCache
from ..overlays.compositor import Compositor
from ..audio import tts
from ..utils import ffmpeg as ff
from ..parsers.script_parser import Scene

log = logging.getLogger("renderer")


class SceneRenderer:
    def __init__(self, cfg, registry, compositor: Compositor, cache: SceneCache):
        self.cfg        = cfg
        self.registry   = registry
        self.compositor = compositor
        self.cache      = cache

    def render(
        self,
        scene: Scene,
        total_scenes: int,
        tmp_dir: Path,
        attempt: int = 0,
    ) -> Path:
        """Render one scene to an MP4 segment. Returns path to segment."""
        idx = scene.number
        scene_dir = tmp_dir / f"scene_{idx:03d}"
        scene_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Build cinematic prompt ─────────────────────────────────────────
        motion   = infer_motion(scene.narration)
        category = infer_category(scene.narration)
        prompt, negative = build_prompt(scene.visual or scene.narration, category, motion)
        log.info(f"[Scene {idx}] prompt: {prompt[:80]}…")

        # ── 2. Generate / cache background frames ─────────────────────────────
        gen     = self.registry.get()
        gc      = self.cfg.generator
        ck      = self.cache.key(
            idx, prompt, gen.name,
            gc.num_frames, gc.num_inference_steps,
            gc.gen_width, gc.gen_height,
        )
        frames  = self.cache.hit(ck) if self.cfg.cache.enabled else None

        if frames is None:
            log.info(f"[Scene {idx}] Generating ({gen.name}) …")
            raw_dir = scene_dir / "raw_frames"
            try:
                frames = gen.generate(prompt, raw_dir, idx)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and attempt == 0:
                    log.warning("GPU OOM — falling back to kenburns")
                    from ..generators.kenburns import KenBurnsGenerator
                    fallback = KenBurnsGenerator(self.cfg.generator)
                    fallback.load()
                    frames = fallback.generate(prompt, raw_dir, idx)
                    fallback.unload()
                else:
                    raise
            if self.cfg.cache.enabled:
                self.cache.store(ck, raw_dir)

        # ── 3. Composite overlays ─────────────────────────────────────────────
        log.info(f"[Scene {idx}] Compositing {len(frames)} frames …")
        comp_dir = scene_dir / "comp"
        comp_frames = self.compositor.composite(
            bg_frames=frames,
            scene_num=idx,
            total_scenes=total_scenes,
            onscreen=scene.onscreen,
            narration=scene.narration,
            out_dir=comp_dir,
        )

        # ── 4. TTS narration ──────────────────────────────────────────────────
        audio_path = scene_dir / "narration.wav"
        tts_dur    = tts.synthesize(scene.narration, audio_path, self.cfg)
        n_frames   = len(comp_frames)
        clip_dur   = max(n_frames / self.cfg.video.fps, tts_dur + self.cfg.render.pause_sec)

        # ── 5. Encode scene MP4 ───────────────────────────────────────────────
        seg_path = tmp_dir / f"seg_{idx:03d}.mp4"
        self._encode_segment(comp_frames, audio_path, clip_dur, seg_path)
        log.info(f"[Scene {idx}] → {seg_path.name}  ({clip_dur:.1f}s)")
        return seg_path

    def _encode_segment(
        self,
        frames: list[Path],
        audio: Path,
        duration: float,
        out: Path,
    ) -> None:
        fps  = self.cfg.video.fps
        W, H = self.cfg.video.width, self.cfg.video.height

        # Frame list file for ffmpeg concat demuxer
        lst = out.parent / f"{out.stem}_frames.txt"
        with open(lst, "w") as f:
            frame_dur = 1.0 / fps
            for p in frames:
                f.write(f"file '{p.as_posix()}'\n")
                f.write(f"duration {frame_dur:.6f}\n")
            # Repeat last frame to fill duration if audio is longer
            if frames:
                f.write(f"file '{frames[-1].as_posix()}'\n")

        codec = ff.video_codec(self.cfg.render.use_nvenc)
        ff.run([
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(lst),
            "-i", str(audio),
            "-vf", f"scale={W}:{H}:flags=lanczos,fps={fps}",
            *codec,
            "-crf", str(self.cfg.render.crf),
            "-c:a", "aac", "-b:a", "192k", "-ar", "24000", "-ac", "1",
            "-pix_fmt", self.cfg.render.pix_fmt,
            "-t", str(duration),
            str(out),
        ], label=f"encode_seg_{out.stem}")
