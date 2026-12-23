"""A dry little drum kit from recordings of a real one: kick, snare and closed hi-hat.

The recordings are long and bright. Each hit is lowered in pitch, cut short and darkened; the kick
is layered with a higher, shorter copy of itself so that it is felt on small speakers too. The
groove follows the piano's own clock, including swing and the slowing down at the end.
"""
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from rulegen.theory import BAR

from . import tone
from .levels import loudness
from .perform import timing

SR, SOURCE_SR = 44100, 48000
KICK_HZ, KICK_FADE = 54, (0.05, 130)  # pitch; seconds at full level, then dB per second
PUNCH_HZ, PUNCH_FADE = 88, (0.03, 260)  # the second layer of the kick
SNARE, GHOST, SNARE_SEMITONES, SNARE_FADE = (14, 21), (4, 7), -2, (0.03, 170)  # softest and loudest recording
HAT_SEMITONES, HAT_FADE = -2, (0.02, 300)
SNARE_LU, HAT_LU = -2.5, -13.0  # loudness next to the kick
CUT, DRIVE = 3000, 1.2
MIDI_KEYS = {"kick": 36, "snare": 38, "hat": 42}


def attack(x):
    m = np.abs(x).max(1)
    return int(np.argmax(m > 0.1 * m.max()))


def rms(x):
    return np.sqrt((x**2).mean())


def lows(x):
    n = 2 * len(x)
    spec, f = np.fft.rfft(x, n), np.fft.rfftfreq(n, 1 / SOURCE_SR)
    spec[(f < 40) | (f > 110)] = 0
    return np.fft.irfft(spec, n)[: len(x)]


def lag(a, b):
    """How many samples b has to wait until its low end moves together with a (up to 6 ms)."""
    a, b = lows(a.mean(1))[:24000], lows(b.mean(1))[:24000]
    return max(range(289), key=lambda k: np.dot(a[k:], b[: len(b) - k]))


def shift(x, semitones):
    """The whole hit played slower or faster, tail included, at 44.1 kHz."""
    n = len(x)
    x = np.vstack([x, np.zeros((4800, 2))])
    x[n - 2400 : n] *= np.linspace(1, 0, 2400)[:, None]
    m = int(round(len(x) * SR / (SOURCE_SR * 2 ** (semitones / 12))))
    old = np.fft.rfft(x, axis=0)
    k = min(len(old), m // 2 + 1)
    new = np.zeros((m // 2 + 1, 2), complex)
    new[:k] = old[:k]
    return np.fft.irfft(new, m, axis=0) * m / len(x)


def shorten(x, fade):
    """Full level for a moment after the attack, then down at a fixed rate."""
    hold, rate = fade
    t = np.arange(len(x)) / SR - attack(x) / SR
    gain = -rate * np.clip(t - hold, 0, None)
    n = int(np.argmax(gain < -70)) or len(x)
    x = x[:n] * 10 ** (gain[:n, None] / 20)
    f = min(441, n)
    x[-f:] *= np.linspace(1, 0, f)[:, None]
    return x


def main_hz(x):
    m = x.mean(1)[: int(0.25 * SOURCE_SR)]
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m)), 1 << 17))
    f = np.fft.rfftfreq(1 << 17, 1 / SOURCE_SR)
    k = (f > 35) & (f < 140)
    return float(f[k][spec[k].argmax()])


class Kit:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.load = lru_cache(None)(self._load)
        self.hit = lru_cache(None)(self._hit)

    def _load(self, mic, kind, name):
        x, sr = sf.read(self.folder / mic / kind / f"{mic}_{name}.flac", always_2d=True)
        if sr != SOURCE_SR:
            raise ValueError(f"unexpected sample rate {sr}")
        return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x

    def usual(self, mic, kind, names):
        return np.mean([rms(self.load(mic, kind, n)[:14400]) for n in names])

    def raw_kick(self, layer, take):
        """Two microphones, moved so that their low ends add up."""
        name, loud = f"kick_snoff_vl{layer}_rr{take}", [f"kick_snoff_vl3_rr{r}" for r in (1, 2, 3, 4)]
        a, b = self.load("mid", "kick", name), self.load("kickmic", "kick", name)
        k = lag(a, b)
        b = np.vstack([np.zeros((k, 2)), b[: len(b) - k]])
        return a / self.usual("mid", "kick", loud) + 1.6 * b / self.usual("kickmic", "kick", loud)

    def raw_snare(self, layer):
        usual = [f"snare_center_vl{v}" for v in range(SNARE[0], SNARE[1] + 1)]
        return sum(gain * self.load(mic, "snare", f"snare_center_vl{layer}") / self.usual(mic, "snare", usual)
                   for mic, gain in (("mid", 1.0), ("lofi", 0.3)))

    def kick(self, layer, take):
        x = self.raw_kick(layer, take)
        down = 12 * np.log2(KICK_HZ / np.median([main_hz(self.raw_kick(3, r)) for r in (1, 2, 3, 4)]))
        a = shorten(shift(x, down), KICK_FADE).mean(1)
        b = shorten(shift(x, down + 12 * np.log2(PUNCH_HZ / KICK_HZ)), PUNCH_FADE).mean(1)
        i, j = attack(a[:, None]), attack(b[:, None])
        b = np.concatenate([np.zeros(max(0, i - j)), b[max(0, j - i) :]])
        n = max(len(a), len(b))
        a, b = np.pad(a, (0, n - len(a))), np.pad(b, (0, n - len(b)))
        same_side = np.dot(a[i : i + 1300], b[i : i + 1300]) >= 0
        b = b * np.abs(a).max() / np.abs(b).max() * (1 if same_side else -1)
        return (a + b)[:, None].repeat(2, 1)

    def _hit(self, kind, layer, take):
        if kind == "kick":
            return self.kick(layer, take)
        if kind == "snare":
            return shorten(shift(self.raw_snare(layer), SNARE_SEMITONES), SNARE_FADE)
        return shorten(shift(self.load("mid", "hh", f"hh_closed_vl{layer}_rr{take}"), HAT_SEMITONES), HAT_FADE)

    def render(self, hits, total_s, rng):
        """hits: from groove(). Returns (n, 2) samples; the overall level is set by the mix."""
        n = int(total_s * SR)
        parts, last, turn = {k: np.zeros((n, 2)) for k in MIDI_KEYS}, None, {}
        for kind, _, _, level, t in hits:
            take, gain = 0, 0
            if kind == "snare":
                low, high = SNARE if level == "main" else GHOST
                layer = last = rng.choice([v for v in range(low, high + 1) if v != last])
                gain = 0 if level == "main" else -4
            else:
                layer = {"kick": (3, 2), "hat": (2, 1)}[kind][level != "main"]
                take = turn[kind, layer] = turn.get((kind, layer), 0) % 4 + 1
                gain = 1 if kind == "kick" and level != "main" else 0
            x = self.hit(kind, layer, take)
            i = int(round(t * SR)) - attack(x)
            x = x[max(0, -i) :]
            i = max(0, i)
            x = x[: max(0, n - i)]
            parts[kind][i : i + len(x)] += x * 10 ** ((gain + rng.uniform(-0.8, 0.8)) / 20)
        kick = loudness(parts["kick"])
        for kind, level in (("snare", SNARE_LU), ("hat", HAT_LU)):
            parts[kind] *= 10 ** ((kick + level - loudness(parts[kind])) / 20)
        x = tone._shape(sum(parts.values()), lambda f: tone.highpass(f, 28) * tone.lowpass(f, CUT, 2) * tone.bell(f, 400, -3))
        return tone._shape(tone.warm(x, DRIVE), lambda f: tone.lowpass(f, CUT * 1.3, 1))


def groove(phrase, bars=None, rng=None):
    """[(kind, bar, step, level, seconds)] for the given bars; by default the drums wait for one bar.

    A closing chord gets one last kick if the drums were playing until then."""
    rng = rng or random.Random(f"drums-{phrase['meta']['seed']}")
    _, _, end, clock, swung, _ = timing(phrase)
    total = phrase["meta"].get("bars", 8)
    bars = range(1, total) if bars is None else sorted(bars)
    out = []

    def add(kind, b, g, level, late, sd=3.0):
        away = max(-2 * sd, min(2 * sd, rng.gauss(0, sd)))
        out.append((kind, b, g, level, clock(swung(b * BAR + g)) + (late + away) / 1000))

    for b in bars:
        last = b == total - 1
        add("kick", b, 0, "main", 8)
        add("kick", b, 30, "main", 9)
        if b % 2 == 0:
            add("kick", b, 21, "soft", 9)
        elif not last:
            add("kick", b, 45, "soft", 9)
        add("snare", b, 12, "main", 15)
        add("snare", b, 36, "main", 15)
        if b % 4 == 3:
            add("snare", b, 45, "ghost", 12)
        if b % 4 == 1:
            add("snare", b, 27, "ghost", 12)
        for k in range(4 if last else 8):
            if rng.random() < 0.92:
                add("hat", b, 6 * k, "main" if k % 2 else "soft", 10)
        if b % 2:
            add("hat", b, 21, "soft", 10)
    if end > total * BAR and total - 1 in bars:
        add("kick", total, 0, "main", 8)
    return out
