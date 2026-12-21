# audio_processing/whisper_transcribe.py

import whisper
from pathlib import Path
import json

AVG_LOGPROB_LOW_CONF_THRESH = -1.0
NO_SPEECH_PROB_HIGH = 0.6

def load_model(model_name="base"):
    return whisper.load_model(model_name)


def transcribe_chunk_with_global_timestamps(model, wav_path, chunk_start_ms):
    """
    Transcribe ONE chunk and produce global timestamps.
    """
    result = model.transcribe(str(wav_path), verbose=False)
    segments_raw = result.get("segments", [])

    entries = []

    for seg in segments_raw:
        local_start = seg["start"]  # seconds inside the chunk
        local_end = seg["end"]

        global_start = (chunk_start_ms / 1000.0) + local_start
        global_end = (chunk_start_ms / 1000.0) + local_end

        avg_lp = seg.get("avg_logprob")
        no_speech = seg.get("no_speech_prob", 0.0)

        low_conf = False
        if avg_lp is not None and avg_lp < AVG_LOGPROB_LOW_CONF_THRESH:
            low_conf = True
        if no_speech is not None and no_speech > NO_SPEECH_PROB_HIGH:
            low_conf = True

        entries.append({
            "start_global": round(global_start, 3),
            "end_global": round(global_end, 3),
            "text": seg.get("text", "").strip(),
            "avg_logprob": avg_lp,
            "no_speech_prob": no_speech,
            "low_confidence": low_conf
        })

    return entries



def transcribe_chunks_with_timestamps(chunks_folder, model_name="base", save_json=None):
    """
    chunks folder contains files like:
      chunk_0001_40000_60000.wav  (start_ms=40000, end_ms=60000)
    """
    model = load_model(model_name)
    folder = Path(chunks_folder)

    all_entries = []

    for wav in sorted(folder.glob("*.wav"), key=lambda p: p.name):
        name = wav.name
        # parse start/end from filename
        # chunk_0002_40000_60000.wav
        parts = name[:-4].split("_")
        start_ms = int(parts[-2])
        end_ms = int(parts[-1])

        entries = transcribe_chunk_with_global_timestamps(model, wav, start_ms)
        all_entries.extend(entries)

    # sort globally by start time
    all_entries.sort(key=lambda x: x["start_global"])

    if save_json:
        with open(save_json, "w", encoding="utf-8") as fh:
            json.dump(all_entries, fh, ensure_ascii=False, indent=2)

    return all_entries

# ADD THIS AT THE VERY BOTTOM OF THE FILE
def transcribe_audio_to_segments(chunks_folder, model_name="base"):
    return transcribe_chunks_with_timestamps(chunks_folder, model_name=model_name)
# Alias expected by batch_run


