# llm/generate_article_simple.py
"""
Simple article generator used by batch_run.py.

Provides:
    generate_article(input_path, outdir, model, api_key)

- input_path: path to timestamped_transcript.json (list of {start_global, text})
- outdir: directory where article.txt, headline.txt, summary.txt, raw_model_output.txt will be written
- model: LLM model name (string) — passed to OpenAI client
- api_key: optional OpenAI key string; if None, will use OPENAI_API_KEY from env/.env

This file also keeps CLI behavior for one-off runs:
    python llm/generate_article_simple.py --input path/to/transcript.json --outdir article_output
"""
from dotenv import load_dotenv
load_dotenv()

import os
import json
import textwrap
import re
from pathlib import Path
from typing import Optional, Dict, Any

# Try to import modern OpenAI client
try:
    from openai import OpenAI
except Exception as e:
    raise RuntimeError("OpenAI client import failed. Install the openai package.") from e

DEFAULT_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
DEFAULT_MAX_TOKENS = int(os.environ.get("SYNTHESIS_MAX_TOKENS", 2000))
DEFAULT_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", 0.0))
END_MARKER = "<END_OF_ARTICLE>"

# ---------------- Helpers ----------------
def _sec_to_clock(ts_seconds: float) -> str:
    ts = int(round(ts_seconds))
    h = ts // 3600
    m = (ts % 3600) // 60
    s = ts % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    else:
        return f"{m:02d}:{s:02d}"

def _load_transcript_text_from_json(path: str) -> str:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # if wrapped in dict try common keys
    if isinstance(data, dict):
        for k in ("segments","transcript","results"):
            if k in data and isinstance(data[k], list):
                data = data[k]
                break
        else:
            # try to extract first list
            for v in data.values():
                if isinstance(v, list):
                    data = v
                    break
    lines = []
    for seg in data:
        try:
            start = float(seg.get("start_global", seg.get("start", 0.0)))
        except Exception:
            start = 0.0
        ts = _sec_to_clock(start)
        t = seg.get("text") or seg.get("transcript") or ""
        lines.append(f"[{ts}] {t.strip()}")
    return "\n".join(lines)

def _build_prompt(transcript_text: str) -> str:
    return textwrap.dedent(f"""
    You are a neutral professional news editor. Given the timestamped transcript below, produce the output:

    Headline: (<=10 words)
    Summary: (exactly 2 sentences)
    Article: (multi-paragraph, attach timestamps like [MM:SS] or [HH:MM:SS] when referencing the transcript)

    Rules:
    - Do NOT invent facts. Use only the transcript for claims.
    - Preserve timestamps exactly as they appear in the transcript.
    - Ensure every sentence is complete; do NOT stop mid-word or mid-sentence.
    - At the very end print the exact token {END_MARKER} on its own line.

    Transcript (timestamps inline):
    -----------------------------
    {transcript_text}
    -----------------------------
    Output only the Headline, Summary, Article, then the {END_MARKER} marker.
    """)

def _simple_parse_output(raw_text: str) -> Dict[str, str]:
    headline = ""
    summary = ""
    article = raw_text

    m_h = re.search(r"Headline:\s*(.*)", raw_text)
    if m_h:
        headline = m_h.group(1).strip()

    m_s = re.search(r"Summary:\s*(.*?)\n\n", raw_text, flags=re.S)
    if m_s:
        summary = m_s.group(1).strip()
    else:
        # fallback: first paragraph after headline
        parts = raw_text.split("\n\n")
        if len(parts) >= 2 and len(headline) > 0:
            summary = parts[1].strip()

    m_a = re.search(r"Article:\s*(.*?)" + re.escape(END_MARKER), raw_text, flags=re.S)
    if m_a:
        article = m_a.group(1).strip()
    else:
        m_a2 = re.search(r"Article:\s*(.*)", raw_text, flags=re.S)
        if m_a2:
            article = m_a2.group(1).strip()

    return {"headline": headline, "summary": summary, "article": article, "raw": raw_text}

def _create_client(api_key: Optional[str]) -> OpenAI:
    if api_key:
        return OpenAI(api_key=api_key)
    env_key = os.getenv("OPENAI_API_KEY")
    if not env_key:
        raise RuntimeError("OPENAI_API_KEY not set. Provide api_key param or set environment variable/.env")
    return OpenAI(api_key=env_key)

# ---------------- Public function expected by batch_run.py ----------------
def generate_article(input_path: str, outdir: str, model: str = DEFAULT_MODEL, api_key: Optional[str] = None, language: str = "English") -> Dict[str, Any]:
    """
    Read timestamped transcript JSON from input_path, produce an article via LLM in the requested language, write outputs to outdir.
    Returns a dict with keys: headline, summary, article, raw
    """
    outdir_p = Path(outdir)
    outdir_p.mkdir(parents=True, exist_ok=True)

    transcript_text = _load_transcript_text_from_json(input_path)
    # Reject overlong input rather than silently dropping transcript content.
    MAX_TRANSCRIPT_CHARS = 30000
    if len(transcript_text) > MAX_TRANSCRIPT_CHARS:
        raise ValueError("Transcript too long; split into shorter input clips.")

    prompt = _build_prompt(transcript_text)

    client = _create_client(api_key)

    messages = [
        {"role": "system", "content": f"You are a neutral news editor. Produce concise factual articles in {language}."},
        {"role": "user", "content": prompt}
    ]

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=DEFAULT_TEMPERATURE,
        max_tokens=DEFAULT_MAX_TOKENS
    )
    raw_output = resp.choices[0].message.content or ""
    if END_MARKER not in raw_output:
        raise RuntimeError("Article response did not contain the expected end marker.")

    # Basic write & parse
    parsed = _simple_parse_output(raw_output)
    (outdir_p / "article.txt").write_text(parsed["article"], encoding="utf-8")
    (outdir_p / "headline.txt").write_text(parsed["headline"] or "", encoding="utf-8")
    (outdir_p / "summary.txt").write_text(parsed["summary"] or "", encoding="utf-8")
    (outdir_p / "raw_model_output.txt").write_text(raw_output, encoding="utf-8")

    return {"headline": parsed["headline"], "summary": parsed["summary"], "article": parsed["article"], "raw": raw_output}

# ---------------- CLI support (keeps old behavior) ----------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="timestamped_transcript.json", help="Path to transcript JSON")
    parser.add_argument("--outdir", "-o", default="article_output", help="Output directory")
    parser.add_argument("--model", "-m", default=DEFAULT_MODEL, help="LLM model name")
    parser.add_argument("--api_key", "-k", default=None, help="OpenAI API key (optional)")
    parser.add_argument("--language", default="English", choices=["English","German","Hindi","Dutch"])
    args = parser.parse_args()

    res = generate_article(args.input, args.outdir, model=args.model, api_key=args.api_key, language=args.language)
    print("Saved article to:", Path(args.outdir) / "article.txt")
    print("Headline:", res["headline"])
    print("Summary:", res["summary"])
