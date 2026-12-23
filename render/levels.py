"""Loudness by ffmpeg (EBU R128), plain gain only: no compressor and no limiter."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100


def measure(path):
    text = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-threads", "1", "-i", str(path), "-af",
                           "loudnorm=print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = json.loads(text[text.rindex("{") : text.rindex("}") + 1])
    return float(m["input_i"]), float(m["input_tp"])


def loudness(x):
    """Integrated loudness of samples, whatever their level."""
    gain = 0.5 / (np.abs(x).max() + 1e-12)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "level.wav"
        sf.write(path, x * gain, SR, subtype="FLOAT")
        return measure(path)[0] - 20 * np.log10(gain)


def save_at(path, x, lufs, ceiling=-1.5, quieter=False):
    """Write x at the given loudness. Returns (loudness, true peak).

    If peaks would clip: raise, or with quieter=True turn the whole file down just enough."""
    sf.write(path, x / (np.abs(x).max() + 1e-9) * 0.5, SR, subtype="FLOAT")
    level, peak = measure(path)
    if quieter:
        lufs = min(lufs, level + ceiling - 0.1 - peak)
    y = x / (np.abs(x).max() + 1e-9) * 0.5 * 10 ** ((lufs - level) / 20)
    sf.write(path, y, SR, subtype="PCM_24")
    level, peak = measure(path)
    if peak > ceiling:
        raise ValueError(f"{path}: true peak {peak} dB is above {ceiling} dB at {lufs} LUFS")
    return level, peak
