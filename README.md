# AI Video Pipeline

Fully local, free pipeline that turns a topic into a narrated infographic YouTube video.

```
Topic → Web Search → LLM Script → Kokoro TTS → AI Video → MP4
```

No API keys. No cloud. Runs on your GPU.

---

## What It Does

1. **Searches the web** for your topic (DuckDuckGo, 6 sources)
2. **Scrapes pages** and falls back to DDG snippets if blocked
3. **Generates a verified script** via `deepseek-r1:8b` (fact-checks, cross-verifies, 6-step pipeline)
4. **Extracts scenes** as structured JSON via `qwen3:latest`
5. **Synthesizes narration** via Kokoro TTS (`bm_george` voice, British English)
6. **Generates background video** per scene using local T2V models
7. **Composites overlays** (title, narration text, progress bar) via Pillow
8. **Stitches final MP4** with xfade crossfades via FFmpeg

---

## Requirements

### System
- Windows / Linux / macOS
- NVIDIA GPU (4 GB+ VRAM minimum, 8 GB+ recommended)
- [Ollama](https://ollama.com) running locally
- [FFmpeg](https://ffmpeg.org) in PATH

### Ollama Models
```bash
ollama pull deepseek-r1:8b
ollama pull qwen3:latest
```

### Python
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate kokoro soundfile
pip install ddgs beautifulsoup4 requests numpy pillow
```

---

## Usage

### Step 1 — Generate Script
```bash
python run_pipeline.py --topic "Black holes explained"
# outputs/script_TIMESTAMP.md  +  outputs/audio_TIMESTAMP.wav
```

Options:
```
--topic   Topic to research (prompted if omitted)
--no-tts  Skip Kokoro TTS
--no-save Don't write output files
```

### Step 2 — Generate Video
```bash
python make_video_ai.py
# auto-picks latest script and best model for your VRAM
```

Options:
```
--script  Path to specific script .md file
--model   Force a specific T2V model (see below)
--music   Path to background music file
```

---

## T2V Model Selection

Auto-selected by VRAM. Override with `--model`.

| Model | Flag | Speed | Quality | VRAM |
|-------|------|-------|---------|------|
| LTX-Video | `ltxvideo` | ~30s/scene | Good | ~6 GB |
| Wan2.1-1.3B | `wan2fast` | ~3 min/scene | Good | ~5 GB |
| AnimateDiff-Lightning | `animatediff` | ~15s/scene | OK | ~6 GB |
| CogVideoX-5b | `cogvideox5b` | ~10 min/scene | Great | ~16 GB |
| Wan2.1-14B | `wan2` | ~20 min/scene | Best | ~22 GB |
| Ken Burns (text only) | `kenburns` | instant | N/A | CPU |

Default: `ltxvideo` (best speed/quality tradeoff).

---

## Output Files

```
outputs/
  script_TIMESTAMP.md    # Full verified script + storyboard table
  audio_TIMESTAMP.wav    # Kokoro narration audio
  AI_video_TIMESTAMP.mp4 # Final video
```

---

## File Overview

| File | Purpose |
|------|---------|
| `run_pipeline.py` | Web search + script generation + TTS |
| `make_video_ai.py` | T2V video builder with overlays and FFmpeg |
| `make_video_final.py` | Text-only polished video (no T2V, instant) |
| `make_video.py` | Basic text card video builder |
| `prompt.txt` | 6-step system prompt for script generation |

---

## Notes

- `deepseek-r1:8b` ignores system prompts — instructions are embedded in the user message
- `<think>...</think>` blocks are stripped from deepseek output automatically
- Storyboard is extracted via a second LLM call (JSON) for robustness
- All T2V models are downloaded automatically on first run from HuggingFace (~5–30 GB)
