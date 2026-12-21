# audio_processing/ffmpeg_utils.py
import subprocess
from pathlib import Path

def extract_audio_to_wav(input_path: str, output_wav: str, sr: int = 16000):
    """
    Extracts audio from input file (mp3/mp4/whatever) and converts to 16kHz mono WAV
    using ffmpeg. Overwrites output_wav if it exists.
    """
    input_path = Path(input_path)
    output_wav = Path(output_wav)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Build ffmpeg command
    cmd = [
        "ffmpeg",
        "-y",                      # overwrite output
        "-i", str(input_path),     # input file
        "-ar", str(sr),            # sampling rate
        "-ac", "1",                # mono
        "-vn",                     # no video
        str(output_wav)
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        # include stderr in error message to help debugging
        raise RuntimeError(f"ffmpeg failed. stderr:\n{e.stderr.decode('utf-8', errors='ignore')}")

    return str(output_wav)

def ensure_wav_exists(input_path: str, default_wav_name="audio_16k_mono.wav"):
    """
    Helper that either returns the WAV path if input is WAV, or converts via ffmpeg.
    """
    p = Path(input_path)
    if p.suffix.lower() in [".wav"]:
        return str(p)
    output = p.parent / default_wav_name
    return extract_audio_to_wav(str(p), str(output))
