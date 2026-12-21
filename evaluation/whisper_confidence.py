# evaluation/whisper_confidence.py
# Minimal whisper confidence helper (drop-in for batch_run.py)
# Simple, robust heuristic based on segment avg_logprob and no_speech_prob.
# Outputs: JSON dict and CSV (per-segment + aggregate).

import json
import csv
from pathlib import Path
from typing import List, Dict, Any

def _norm_avg_logprob(avg_logprob: float) -> float:
    """
    Map avg_logprob (typically negative, e.g. -1 .. -20) to [0,1].
    Heuristic: clamp -20..0 -> 0..1
    """
    if avg_logprob is None:
        return 0.5
    v = float(avg_logprob)
    v = max(min(v, 0.0), -20.0)
    return (v + 20.0) / 20.0  # -20 -> 0.0, 0 -> 1.0

def _combine_conf(avg_lp_norm: float, no_speech_prob: float) -> float:
    """Combine avg_logprob_norm and no_speech_prob into a final confidence [0,1]."""
    if no_speech_prob is None:
        no_speech_prob = 0.0
    # high no_speech_prob reduces confidence
    conf = avg_lp_norm * (1.0 - no_speech_prob)
    # clamp
    return max(0.0, min(1.0, conf))

def compute_confidence_for_segments(segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    segments: list of {start_global, end_global, text, avg_logprob (optional), no_speech_prob (optional)}
    Returns a dict containing per-segment confidences and aggregated summaries.
    """
    per_seg = []
    total_dur = 0.0
    weighted_sum = 0.0
    for s in segments:
        start = float(s.get("start_global", 0.0))
        end = float(s.get("end_global", start))
        dur = max(0.0, end - start)
        total_dur += dur
        avg_lp = s.get("avg_logprob", None)
        no_speech = s.get("no_speech_prob", 0.0)
        lp_norm = _norm_avg_logprob(avg_lp)
        conf = _combine_conf(lp_norm, no_speech)
        per_seg.append({
            "start_global": start,
            "end_global": end,
            "duration": round(dur, 3),
            "text": s.get("text",""),
            "avg_logprob": avg_lp,
            "no_speech_prob": no_speech,
            "confidence": round(conf, 4)
        })
        weighted_sum += conf * dur

    overall_confidence = round((weighted_sum / total_dur) if total_dur > 0 else (sum(x['confidence'] for x in per_seg)/len(per_seg) if per_seg else 0.0), 4)
    mean_confidence = round((sum(x['confidence'] for x in per_seg) / len(per_seg)) if per_seg else 0.0, 4)

    return {
        "file_confidence": overall_confidence,
        "mean_confidence": mean_confidence,
        "total_speech_seconds": round(total_dur,3),
        "segments": per_seg
    }

def save_confidence_files(conf_obj: Dict[str, Any], outdir: str):
    """
    Write whisper_confidence_out.json and whisper_confidence_out.csv into outdir.
    """
    outp = Path(outdir)
    outp.mkdir(parents=True, exist_ok=True)

    json_path = outp / "whisper_confidence_out.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(conf_obj, fh, ensure_ascii=False, indent=2)

    # CSV: per-segment rows
    csv_path = outp / "whisper_confidence_out.csv"
    segs = conf_obj.get("segments", [])
    with open(csv_path, "w", encoding="utf-8", newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(["start_global","end_global","duration","confidence","avg_logprob","no_speech_prob","text"])
        for s in segs:
            writer.writerow([
                s.get("start_global"),
                s.get("end_global"),
                s.get("duration"),
                s.get("confidence"),
                s.get("avg_logprob"),
                s.get("no_speech_prob"),
                s.get("text","").replace("\n"," ").strip()
            ])
