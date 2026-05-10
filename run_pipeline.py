#!/usr/bin/env python3
"""
Research a topic online, generate a verified YouTube infographic script,
normalize storyboard to canonical table, and generate Kokoro voiceover.

Usage:
  python run_pipeline.py --topic "your topic"
  python run_pipeline.py --topic "your topic" --no-tts
  python run_pipeline.py                       # interactive prompt
"""

import ollama
import argparse
import sys
import re
import json
import numpy as np
import requests
import soundfile as sf
from datetime import datetime
from pathlib import Path
try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS
from bs4 import BeautifulSoup
from kokoro import KPipeline

PROMPT_FILE  = Path(__file__).parent / "prompt.txt"
SCRIPT_MODEL = "deepseek-r1:8b"
SCENE_MODEL  = "qwen3.5:latest" # fast structured extraction for scene JSON
NUM_RESULTS  = 6
MAX_CHARS_PER_PAGE = 3000

KOKORO_VOICE = "bm_george"
KOKORO_LANG  = "en-gb"

CANONICAL_HEADER = "| Scene # | Narration | Onscreen Text | Visual Prompt |"
CANONICAL_SEP    = "|---------|-----------|---------------|---------------|"


# ── web search ────────────────────────────────────────────────────────────────
def read_system_prompt() -> str:
    if not PROMPT_FILE.exists():
        sys.exit(f"Error: {PROMPT_FILE} not found.")
    return PROMPT_FILE.read_text(encoding="utf-8")


def fetch_page_text(url: str) -> str:
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)[:MAX_CHARS_PER_PAGE]
    except Exception as e:
        return f"[fetch failed: {e}]"


def search_and_collect(topic: str) -> str:
    print(f"[Searching: {topic!r} ...]\n")
    collected: list[str] = []
    with DDGS() as ddgs:
        results = list(ddgs.text(topic, max_results=NUM_RESULTS))

    for i, r in enumerate(results, 1):
        url     = r.get("href", "")
        title   = r.get("title", "")
        snippet = r.get("body", "")          # DDG snippet — always available
        print(f"  [{i}/{len(results)}] {title[:65]}")

        # Try full page; fall back to DDG snippet
        page_text = fetch_page_text(url)
        if page_text.startswith("[fetch failed") or len(page_text.strip()) < 100:
            page_text = snippet
            print(f"             (using snippet fallback)")

        collected.append(
            f"--- SOURCE {i}: {title}\nURL: {url}\n\n{page_text}\n"
        )

    total_chars = sum(len(c) for c in collected)
    print(f"\n[Collected {total_chars:,} chars from {len(results)} sources]\n")
    return "\n".join(collected)


# ── scene extraction via LLM (robust, no regex) ───────────────────────────────
def extract_scenes_via_llm(script: str) -> list[dict]:
    """Ask a fast LLM to pull scenes from the script as JSON."""
    print("[Extracting scenes via LLM...]")
    prompt = f"""Read this YouTube video script and extract ALL scenes from the storyboard or script sections.

Return ONLY a JSON array. No explanation. No markdown. No code block. Raw JSON only.

Format:
[
  {{"number": 1, "narration": "exact words spoken", "onscreen": "text shown on screen", "visual": "description for AI video generation"}},
  {{"number": 2, ...}}
]

Rules:
- Extract every scene/section (HOOK, INTRO, MAIN CONTENT, KEY FACTS, CONCLUSION, CALL TO ACTION)
- narration: the words the narrator speaks
- onscreen: title text or bullet points shown on screen
- visual: vivid description for generating background video (no text, cinematic)
- Include ALL scenes, minimum 5

SCRIPT:
{script[:6000]}"""

    try:
        resp = ollama.chat(
            model=SCENE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1},
        )
        raw = resp["message"]["content"].strip()
        # Strip any accidental markdown fencing
        raw = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`")
        scenes = json.loads(raw)
        if isinstance(scenes, list) and scenes:
            return scenes
    except Exception as e:
        print(f"[LLM scene extraction failed: {e}]")
    return []


def normalize_storyboard(script: str) -> str:
    """Replace storyboard section with canonical table."""
    scenes = extract_scenes_via_llm(script)
    if not scenes:
        print("[Warning] Could not extract scenes — script saved as-is.")
        return script

    rows = [CANONICAL_HEADER, CANONICAL_SEP]
    for s in scenes:
        num    = str(s.get("number", len(rows)-1))
        narr   = str(s.get("narration", "")).replace("\n", " ").replace("|", "/")[:400]
        screen = str(s.get("onscreen",  "")).replace("\n", " ").replace("|", "/")[:200]
        visual = str(s.get("visual",    "")).replace("\n", " ").replace("|", "/")[:200]
        rows.append(f"| {num} | {narr} | {screen} | {visual} |")

    table = "\n".join(rows)
    print(f"[Storyboard] {len(scenes)} scenes extracted.")

    # Replace existing storyboard section
    replaced = re.sub(
        r"(\*{0,2}4\.?\s*Storyboard[^\n]*\*{0,2}\n)(.*?)(\n\*{0,2}5\.)",
        f"**4. Storyboard (Scene-by-scene)**\n\n{table}\n\n**5.",
        script, flags=re.DOTALL | re.IGNORECASE, count=1,
    )
    if replaced != script:
        return replaced

    # Fallback: append
    return script + f"\n\n---\n\n**4. Storyboard (Scene-by-scene)**\n\n{table}\n"


# ── TTS ───────────────────────────────────────────────────────────────────────
def extract_narration(script: str) -> str:
    narrations = []
    for row in script.splitlines():
        cells = [c.strip() for c in row.split("|")]
        # canonical row: ['', scene#, narration, onscreen, visual, '']
        if len(cells) >= 4 and cells[1].strip().isdigit():
            narrations.append(cells[2].strip())
    if narrations:
        return " ".join(narrations)
    lines = re.findall(r"(?i)narration[:\s]+(.+)", script)
    return " ".join(lines) if lines else ""


def tts_kokoro(text: str, out_path: Path) -> None:
    print(f"\n[Kokoro TTS → {out_path.name}]")
    pipeline = KPipeline(lang_code=KOKORO_LANG)
    chunks   = [a for _, _, a in pipeline(text, voice=KOKORO_VOICE, speed=1.0)]
    if not chunks:
        print("[TTS error: no audio]")
        return
    sf.write(str(out_path), np.concatenate(chunks), samplerate=24000)
    print(f"[Audio saved → {out_path}]")


# ── main pipeline ─────────────────────────────────────────────────────────────
def run(topic: str, save: bool = True, tts: bool = True) -> None:
    raw_content   = search_and_collect(topic)
    system_prompt = read_system_prompt()

    # Embed instructions + content in user turn — deepseek-r1:8b ignores system prompt
    user_message = (
        f"{system_prompt}\n\n"
        f"---\n\n"
        f"Topic: {topic}\n\n"
        f"=== INPUT: RAW RESEARCH CONTENT FROM {NUM_RESULTS} INTERNET SOURCES ===\n\n"
        f"{raw_content}\n\n"
        f"=== END OF INPUT ===\n\n"
        f"The input above is the raw content. Begin the 6-step pipeline now. "
        f"Do NOT ask for more content. Generate the full output immediately."
    )

    print(f"[Model: {SCRIPT_MODEL}  |  Generating script...]\n{'─'*70}")

    output_parts: list[str] = []
    for chunk in ollama.chat(
        model=SCRIPT_MODEL,
        messages=[
            {"role": "user", "content": user_message},
        ],
        stream=True,
    ):
        text = chunk["message"]["content"]
        print(text, end="", flush=True)
        output_parts.append(text)

    print(f"\n{'─'*70}")

    raw_script = "".join(output_parts)
    # Strip deepseek-r1 thinking blocks if present
    clean_script = re.sub(r"<think>.*?</think>", "", raw_script, flags=re.DOTALL).strip()

    print("\n[Normalizing storyboard...]")
    final_script = normalize_storyboard(clean_script)

    if save and output_parts:
        out_dir = Path(__file__).parent / "outputs"
        out_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file  = out_dir / f"script_{timestamp}.md"
        out_file.write_text(final_script, encoding="utf-8")
        print(f"[Saved → {out_file}]")

        if tts:
            narration  = extract_narration(final_script)
            if narration:
                audio_file = out_dir / f"audio_{timestamp}.wav"
                tts_kokoro(narration, audio_file)
            else:
                print("[TTS skipped: no narration found]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research a topic and generate a YouTube infographic script."
    )
    parser.add_argument("--topic", "-t", metavar="TOPIC")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-tts",  action="store_true")
    args, _ = parser.parse_known_args()

    topic = args.topic or input("Enter topic to research: ").strip()
    if not topic:
        sys.exit("Error: no topic provided.")

    run(topic, save=not args.no_save, tts=not args.no_tts)


if __name__ == "__main__":
    main()
