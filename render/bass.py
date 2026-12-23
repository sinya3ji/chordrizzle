"""A finger-picked electric bass, one recording per key, played one note at a time.

Every note is tuned, moved by at most two semitones when its own recording was just used, and set
to the same loudness. The tone keeps the lowest octave, leaves room for the pianist's left hand and
takes the top off. numpy only.
"""
from pathlib import Path

import numpy as np
import soundfile as sf

from . import tone

SR = 44100
KEYS = {"E": 28, "F": 29, "F#": 30, "G": 31, "G#": 32, "A": 33, "A#": 34, "B": 35, "C": 36, "C#": 37, "D": 38, "D#": 39}
REACH = 2  # semitones a recording may be moved
FADE = 0.075  # seconds at the end of a note


def curve(f):
    return tone.highpass(f, 28, 3) * tone.bell(f, 47, 4, 0.6) * tone.bell(f, 175, -6, 0.5) * tone.lowpass(f, 3500, 2)


def shape(x):
    """The tone as a minimum-phase filter, so that nothing sounds before the attack."""
    n = tone.fast_size(len(x) + SR)
    n += n % 2
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1e-3)
    k = np.fft.irfft(np.log(np.maximum(curve(f), 1e-5)), n)
    k[1 : n // 2] *= 2
    k[n // 2 + 1 :] = 0
    return np.fft.irfft(np.fft.rfft(x, n) * np.exp(np.fft.rfft(k, n)), n)[: len(x)]


def pitch_of(x, sr, near):
    """Fundamental within 1.5 semitones of `near`, from the energy of its first five partials."""
    n = 1 << 19
    w = x[int(0.15 * sr) : int(1.65 * sr)]
    spec = np.abs(np.fft.rfft(w * np.hanning(len(w)), n))
    f = near * 2 ** (np.arange(-150, 151) / 1200)
    score = sum(np.log(np.interp(f * h, np.arange(len(spec)) * sr / n, spec) + 1e-6 * spec.max()) for h in range(1, 6))
    return f[score.argmax()]


def shift(x, semitones, sr):
    """The recording moved by some semitones and brought to 44.1 kHz."""
    x = x.copy()
    a, b = int(0.002 * sr), int(0.03 * sr)
    x[:a] *= np.linspace(0, 1, a)
    x[-b:] *= np.linspace(1, 0, b)
    n = tone.fast_size(len(x) + sr // 4)
    m = int(round(n * SR / (sr * 2 ** (semitones / 12))))
    old = np.fft.rfft(x, n)
    k = min(len(old), m // 2 + 1)
    new = np.zeros(m // 2 + 1, complex)
    new[:k] = old[:k]
    return np.fft.irfft(new, m) * m / n


def ear_level(x):
    """Loudness of the first 0.6 s, close to the weighting of loudness meters."""
    w = x[: int(0.6 * SR)]
    f = np.maximum(np.fft.rfftfreq(len(w), 1 / SR), 1e-3)
    return 10 * np.log10((np.abs(np.fft.rfft(w) * tone.highpass(f, 38, 2)) ** 2).sum() / len(w) ** 2)


def onset(x):
    e = np.sqrt(np.convolve(x**2, np.ones(220) / 220, "same"))
    return int(np.argmax(e > 0.2 * e.max()))


class Bass:
    def __init__(self, folder):
        self.files = {key: Path(folder) / f"{name}.flac" for name, key in KEYS.items()}
        self.notes = {}

    def note(self, key, pitch):
        """(sound of the recording of `key` at `pitch`, its onset, its level)"""
        if (key, pitch) not in self.notes:
            x, sr = sf.read(self.files[key], always_2d=True)
            x = x.mean(1)
            near = 440 * 2 ** ((key - 69) / 12)
            cents = 1200 * np.log2(pitch_of(x, sr, near) / near)
            x = shift(x, pitch - key - cents / 100, sr)
            at = onset(x)
            self.notes[key, pitch] = x, at, ear_level(shape(x)[at:])
        return self.notes[key, pitch]

    def render(self, played, total_s):
        """played: notes from perform_bass(). Returns (n, 2) samples; the overall level is set by the mix."""
        n = int(total_s * SR)
        out, count, last = np.zeros(n + SR), {}, None
        for start, end, pitch, vel, _ in played:
            takes = sorted((k for k in self.files if abs(k - pitch) <= REACH), key=lambda k: (abs(k - pitch), -k))
            if not takes:
                raise ValueError(f"pitch {pitch} is outside the bass range")
            turn = count.get(pitch, 0)
            if len(takes) > 1 and takes[turn % len(takes)] == last:  # never the same recording twice in a row
                turn += 1
            count[pitch] = turn + 1
            last = takes[turn % len(takes)]
            x, at, level = self.note(last, pitch)
            i = int(start * SR) - at
            x = x[max(0, -i) :]
            i = max(0, i)
            stop, fade = min(len(x), int((end - 0.004) * SR) - i), int(FADE * SR)
            x = x[:stop] * 10 ** (((vel - 60) * 0.25 - level) / 20)
            fade = min(fade, len(x))
            x[len(x) - fade :] *= np.cos(np.linspace(0, np.pi, fade)) / 2 + 0.5
            out[i : i + len(x)] += x
        out = shape(out)[:n]
        return tone.room(np.stack([out, out], 1), 0.9, 0.05, 2200)
