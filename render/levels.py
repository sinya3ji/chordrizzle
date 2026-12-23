"""Loudness by ffmpeg (EBU R128), plain gain only: no compressor and no limiter."""
import json
import subprocess

import numpy as np
import soundfile as sf

SR = 44100


def measure(path):
    text = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-threads", "1", "-i", str(path), "-af",
                           "loudnorm=print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = json.loads(text[text.rindex("{") : text.rindex("}") + 1])
    return float(m["input_i"]), float(m["input_tp"])


def save_at(path, x, lufs, ceiling=-1.5):
    """Write x at the given loudness. Returns (loudness, true peak); raises if peaks would clip."""
    sf.write(path, x / (np.abs(x).max() + 1e-9) * 0.5, SR, subtype="FLOAT")
    level, _ = measure(path)
    y = x / (np.abs(x).max() + 1e-9) * 0.5 * 10 ** ((lufs - level) / 20)
    sf.write(path, y, SR, subtype="PCM_24")
    level, peak = measure(path)
    if peak > ceiling:
        raise ValueError(f"{path}: true peak {peak} dB is above {ceiling} dB at {lufs} LUFS")
    return level, peak
