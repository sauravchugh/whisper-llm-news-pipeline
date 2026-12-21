# audio_processing/ffmpeg_split.py
import subprocess
import re
from pathlib import Path
import math
import shlex

def run_cmd(cmd):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate()
    return out, err, proc.returncode

def get_duration_seconds(audio_path: str) -> float:
    """
    Use ffprobe to get total duration (seconds) of the audio file.
    """
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of",
        "default=noprint_wrappers=1:nokey=1", str(audio_path)
    ]
    out, err, code = run_cmd(cmd)
    if code != 0 or not out.strip():
        raise RuntimeError(f"ffprobe failed: {err[:200]}")
    return float(out.strip())

def detect_silences(wav_path, silence_threshold="-35dB", silence_duration=0.5):
    """
    Return list of silence intervals as (start, end) in seconds.
    Uses ffmpeg's silencedetect; parses stderr for silence_start/silence_end.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(wav_path),
        "-af", f"silencedetect=noise={silence_threshold}:d={silence_duration}",
        "-f", "null", "-"
    ]
    _, stderr, code = run_cmd(cmd)
    if code not in (0, 1):  # ffmpeg often returns 1 for this operation even on success
        raise RuntimeError(f"ffmpeg silencedetect failed: {stderr[:200]}")

    silence_starts = []
    silence_ends = []
    # parse lines robustly
    for line in stderr.splitlines():
        line = line.strip()
        m = re.search(r"silence_start:\s*([-+]?[0-9]*\.?[0-9]+)", line)
        if m:
            silence_starts.append(float(m.group(1)))
        m2 = re.search(r"silence_end:\s*([-+]?[0-9]*\.?[0-9]+)\s*\|\s*silence_duration:\s*([-+]?[0-9]*\.?[0-9]+)", line)
        if m2:
            silence_ends.append(float(m2.group(1)))
    # Build intervals: pair starts and ends safely
    intervals = []
    si = 0
    ei = 0
    # If first silence_end appears before any silence_start, assume silence from 0.0
    if silence_ends and (not silence_starts or silence_ends[0] < silence_starts[0]):
        intervals.append((0.0, silence_ends[0]))
        ei = 1
    # Pair remaining starts with next end (if available)
    while si < len(silence_starts):
        s = silence_starts[si]
        # find the next end that is after s
        end = None
        while ei < len(silence_ends):
            if silence_ends[ei] > s:
                end = silence_ends[ei]
                ei += 1
                break
            ei += 1
        if end is None:
            # no corresponding end -> silence runs to EOF; mark until a large number, caller will clamp
            intervals.append((s, None))
        else:
            intervals.append((s, end))
        si += 1

    # any trailing silence_end without start? unlikely, but already handled earlier
    return intervals

def build_non_silent_segments(silence_intervals, total_duration):
    """
    Given silence_intervals list (start, end or end None), build list of non-silent segments
    as (ns_start, ns_end). Clamp to [0, total_duration].
    """
    nonsilent = []
    cur = 0.0
    for s, e in silence_intervals:
        # clamp silence start
        s = 0.0 if s is None else max(0.0, s)
        if s > cur:
            nonsilent.append((cur, min(s, total_duration)))
        # move cur after silence end
        if e is None:
            cur = total_duration
            break
        else:
            cur = min(total_duration, e)
    # remainder
    if cur < total_duration:
        nonsilent.append((cur, total_duration))
    # filter out zero-length
    nonsilent = [(round(a, 3), round(b, 3)) for a, b in nonsilent if b - a > 0.05]
    return nonsilent

def ffmpeg_cut_segment(input_path, start_sec, end_sec, out_path):
    """
    Cut with ffmpeg using -ss and -to. Re-encode to wav.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", str(input_path),
        "-ss", str(start_sec),
        "-to", str(end_sec),
        "-ar", "16000", "-ac", "1",
        str(out_path)
    ]
    out, err, code = run_cmd(cmd)
    if code not in (0,1):
        raise RuntimeError(f"ffmpeg cut failed: {err[:200]}")

def split_audio(wav_path, out_dir, max_chunk_sec=15, silence_threshold="-35dB", silence_duration=0.5):
    """
    Robust splitter:
     - detects silences with ffmpeg
     - builds non-silent segments
     - forces split of any segment longer than max_chunk_sec into smaller pieces
     - avoids writing zero-byte files
    Returns list of created chunk paths (strings).
    """
    wav_path = Path(wav_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_dur = get_duration_seconds(wav_path)
    silence_intervals = detect_silences(wav_path, silence_threshold=silence_threshold, silence_duration=silence_duration)
    nonsilent = build_non_silent_segments(silence_intervals, total_dur)

    chunks = []
    idx = 0
    for seg_start, seg_end in nonsilent:
        seg_len = seg_end - seg_start
        if seg_len <= 0:
            continue
        if seg_len <= max_chunk_sec:
            # write directly (ensure > 0.2s)
            if seg_end - seg_start >= 0.2:
                out_file = out_dir / f"chunk_{idx:04d}_{int(seg_start*1000)}_{int(seg_end*1000)}.wav"
                ffmpeg_cut_segment(wav_path, seg_start, seg_end, out_file)
                # verify filesize > 100 bytes
                if out_file.exists() and out_file.stat().st_size > 100:
                    chunks.append(str(out_file))
                    idx += 1
                else:
                    if out_file.exists():
                        out_file.unlink()
        else:
            # split into sub-chunks
            num_parts = math.ceil(seg_len / max_chunk_sec)
            for k in range(num_parts):
                sub_start = seg_start + k * max_chunk_sec
                sub_end = min(seg_end, sub_start + max_chunk_sec)
                if sub_end - sub_start < 0.2:
                    continue
                out_file = out_dir / f"chunk_{idx:04d}_{int(sub_start*1000)}_{int(sub_end*1000)}.wav"
                ffmpeg_cut_segment(wav_path, sub_start, sub_end, out_file)
                if out_file.exists() and out_file.stat().st_size > 100:
                    chunks.append(str(out_file))
                    idx += 1
                else:
                    if out_file.exists():
                        out_file.unlink()
    return chunks
