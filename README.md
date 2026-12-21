# Multilingual Audio-to-Article Pipeline

An academic software engineering project at Hochschule Hof (Industry 4.0, Winter 2025/26), by Saurav Chugh. It turns broadcast-style audio into timestamped transcripts and draft news articles, with confidence and fluency signals to help identify where outputs need review.

## Architecture

```mermaid
flowchart LR
 A[Audio] --> B[FFmpeg silence-aware chunks]
 B --> C[Local Whisper ASR]
 C --> D[Timestamped transcript]
 D --> E[Segment confidence report]
 D --> F[GPT article generator]
 F --> G[Headline, summary, article]
 G --> H[Optional language-model perplexity]
```

- FFmpeg/ffprobe detect silence and split audio into chunks of up to 15 seconds.
- Whisper restores global timestamps using chunk offsets and reports average log probability and no-speech probability.
- Confidence scoring calculates per-segment signals and mean/duration-weighted aggregates. These are heuristic uncertainty indicators, not verified accuracy.
- GPT-4o-mini was used for structured article generation, with prompt instructions to keep facts grounded in the transcript, preserve timestamps, and return a headline, summary and article.
- XGLM-564M was used for the reported multilingual fluency evaluation; this portfolio includes an optional independent fluency evaluator.

## Original evaluation: 12 clips, four languages

These figures come from the combined final results CSV used in the original term paper (not a new run). Each language has three news clips. Source recordings came from BBC News, BBC Hindi, DW Deutsch and NU.nl. The numeric metrics are included below, with short, attributed generated excerpts and source links; the original broadcast audio and full news transcripts are not redistributed. One complete generated draft is shown separately.

| Language | Clips | Mean segment confidence | Mean perplexity |
|---|---:|---:|---:|
| English | 3 | 0.8533 | 14.28 |
| German | 3 | 0.9159 | 42.82 |
| Hindi | 3 | 0.7567 | 51.27 |
| Dutch | 3 | 0.8106 | 84.77 |

See [four generated article samples with original source links](examples/historical-samples.md) and [a complete generated English article](examples/english-full-article.md), plus [all twelve recorded observations](results/historical_metrics.csv) or run `python report_results.py` to reproduce the means without an API key or model downloads.

**What I learned:** The weakest Dutch sample had mean confidence 0.6894 and perplexity 143.34. Higher-confidence Dutch examples had lower perplexity. The Hindi samples showed a similar descriptive trend. German showed that high ASR confidence does not guarantee easy-to-predict article text. Qualitative analysis also found confident but incorrect words in transcripts, and omission of unclear segments in generated drafts.

**Limitations:** Three clips per language are too few for strong statistical conclusions. Perplexity depends on tokenizer, evaluator, language and scoring procedure; it is not directly comparable as a calibrated quality score. Confidence is not word error rate, and neither metric measures factual correctness. This was exploratory research, not a production newsroom system. Human verification is still necessary. The portfolio's optional token-weighted evaluator is a refactor, not a claim that the archived scores were recalculated with it.

## Try it locally

Install Python (tested with 3.13), FFmpeg and ffprobe on PATH. The Python packages can be installed into a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python report_results.py
python -m unittest discover -s tests -v
```

### Transcribe without API credits

The included synthetic audio demonstrates real local transcription and uncertainty scoring. The first run may download Whisper weights.

```bash
python run_pipeline.py --input examples/demo.wav --output runs/local-demo --transcribe-only
```

The pipeline writes chunks, timestamped transcript JSON, and confidence CSV/JSON. The [saved synthetic transcript](examples/timestamped_transcript.json) and [confidence report](examples/whisper_confidence_out.json) are actual outputs of a local Whisper base smoke test.

### Generate an article (requires your own funded OpenAI API key)

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Never commit the `.env` file. Only feed audio you are permitted to process; the transcript is sent to the configured OpenAI API.

```bash
python run_pipeline.py --input examples/demo.wav --output runs/article-demo --language English
```

Add `--score-fluency` to calculate an optional XGLM-based perplexity signal (first run may download model weights). Choose a fresh output directory for each run. Available output languages: English, German, Hindi, Dutch.

**Verification status:** Local audio splitting, Whisper transcription, confidence scoring, article-output parsing (test fixture) and perplexity calculation (GPT-2 smoke test) were validated in December 2026. Live GPT generation was previously used for the original experiments but could not be rerun in December 2026 because the existing API credit balance was exhausted. The portfolio does not present mocked results as live generation.

## Repository layout

- `audio_processing/`: silence-aware chunking and transcription
- `llm/`: prompted article generation and response parsing
- `evaluation/`: confidence proxy and optional fluency scoring
- `results/`: final archived numeric evaluation
- `examples/`: synthetic input and authentic offline test outputs
- `tests/`: small deterministic tests
- `run_pipeline.py`: single-input command-line entry point

This is a cleaned portfolio copy of the original university project. It preserves the core implementation and historical results, adds a safer single-input runner, makes the output language configurable, and excludes private files, credentials, source recordings and coursework documents.
