#!/usr/bin/env python3
"""
AI Documentary Video Pipeline — v2
Modular, resumable, GPU-efficient, production-grade.

Usage:
  python make_video_v2.py
  python make_video_v2.py --script outputs/script_X.md
  python make_video_v2.py --model ltxvideo --aspect 16:9
  python make_video_v2.py --model wan2fast --music music.mp3 --steps 25
  python make_video_v2.py --no-cache   # force regenerate all scenes
"""

import argparse
import sys
from pathlib import Path

from video_pipeline import VideoPipeline, PipelineConfig, VideoConfig, GeneratorConfig
from video_pipeline.config.settings import CacheConfig


def latest_script(output_dir: Path) -> Path | None:
    scripts = sorted(output_dir.glob("script_*.md"), key=lambda p: p.stat().st_mtime)
    return scripts[-1] if scripts else None


def main():
    parser = argparse.ArgumentParser(description="AI Documentary Video Generator v2")
    parser.add_argument("--script",  "-s", metavar="FILE",
                        help="Path to script .md file (default: latest in outputs/)")
    parser.add_argument("--music",   "-m", metavar="FILE",
                        help="Background music file")
    parser.add_argument("--output",  "-o", metavar="FILE",
                        help="Output MP4 path")
    parser.add_argument("--model", default=None,
                        choices=["wan2","wan2fast","cogvideox5b","ltxvideo","animatediff","kenburns"],
                        help="Force a T2V model (default: auto by VRAM)")
    parser.add_argument("--aspect", default="16:9",
                        choices=["16:9","9:16","1:1"],
                        help="Output aspect ratio")
    parser.add_argument("--steps",  type=int, default=20,
                        help="Inference steps (more = better quality, slower)")
    parser.add_argument("--frames", type=int, default=49,
                        help="Frames per scene to generate")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable scene cache (regenerate everything)")
    parser.add_argument("--no-nvenc", action="store_true",
                        help="Disable NVENC even if available")
    args, _ = parser.parse_known_args()

    # Resolve script path
    out_dir  = Path("outputs")
    script   = Path(args.script) if args.script else latest_script(out_dir)
    if not script or not script.exists():
        sys.exit("Error: no script found. Run run_pipeline.py first or pass --script.")

    print(f"[Script]  {script.name}")

    # Build config
    cfg = PipelineConfig(
        video=VideoConfig(aspect=args.aspect),
        generator=GeneratorConfig(
            model_override=args.model,
            num_inference_steps=args.steps,
            num_frames=args.frames,
        ),
        cache=CacheConfig(enabled=not args.no_cache),
    )
    if args.no_nvenc:
        cfg.render.use_nvenc = False

    music  = Path(args.music)  if args.music  else None
    output = Path(args.output) if args.output else None

    pipeline = VideoPipeline(cfg)
    result   = pipeline.run(script, music, output)
    print(f"\n✓ Video ready → {result}")


if __name__ == "__main__":
    main()
