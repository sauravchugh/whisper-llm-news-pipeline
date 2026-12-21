"""Run one audio-to-article job, without overwriting existing results."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Audio file supported by FFmpeg")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--language", default="English", choices=["English", "German", "Hindi", "Dutch"])
    parser.add_argument("--whisper-model", default="base")
    parser.add_argument("--transcribe-only", action="store_true", help="No API key or GPT call needed")
    parser.add_argument("--score-fluency", action="store_true", help="Optional XGLM perplexity; requires article generation")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Input file does not exist")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose an empty/new output directory")
    if args.transcribe_only and args.score_fluency:
        parser.error("--score-fluency requires article generation")

    from audio_processing.ffmpeg_split import split_audio
    from audio_processing.whisper_transcribe import transcribe_audio_to_segments
    from evaluation.whisper_confidence import compute_confidence_for_segments, save_confidence_files

    args.output.mkdir(parents=True, exist_ok=True)
    chunks = args.output / "chunks"
    created = split_audio(str(args.input), str(chunks))
    if not created:
        raise RuntimeError("No non-silent audio chunks were generated")
    segments = transcribe_audio_to_segments(str(chunks), model_name=args.whisper_model)
    if not segments or not any(s.get("text", "").strip() for s in segments):
        raise RuntimeError("No speech was transcribed")
    transcript = args.output / "timestamped_transcript.json"
    transcript.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    confidence = compute_confidence_for_segments(segments)
    save_confidence_files(confidence, str(args.output))
    print(f"Transcribed {len(segments)} segments; mean confidence proxy {confidence['mean_confidence']:.4f}")
    print(f"Outputs: {args.output}")
    if args.transcribe_only:
        return

    from llm.generate_article_simple import generate_article
    result = generate_article(str(transcript), str(args.output), language=args.language)
    if not result["article"]:
        raise RuntimeError("No article text was returned")
    print("Article:", args.output / "article.txt")

    if args.score_fluency:
        from evaluation.fluency import perplexity
        score = perplexity(result["article"])
        (args.output / "perplexity.json").write_text(json.dumps(score, indent=2), encoding="utf-8")
        print("Fluency proxy:", score["perplexity"])


if __name__ == "__main__":
    main()
