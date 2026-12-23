"""Four tone treatments for the piano. numpy only, no added noise, no outside recordings."""
import numpy as np

SR = 44100


def fast_size(n):
    """Smallest 2^a * 3^b * 5^c >= n; other FFT lengths can be many times slower."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p3 = p5
        while p3 < best:
            size = p3 << max(0, (-(-n // p3) - 1).bit_length())
            best = min(best, size) if size >= n else best
            p3 *= 3
        p5 *= 5
    return best


def _shape(x, curve):
    """Zero-phase filter from a magnitude curve over frequency."""
    n = fast_size(len(x) + SR)
    f = np.fft.rfftfreq(n, 1 / SR)
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * curve(np.maximum(f, 1e-3))[:, None], n, axis=0)[: len(x)]


def lowpass(f, hz, order=2):
    return 1 / np.sqrt(1 + (f / hz) ** (2 * order))


def highpass(f, hz, order=2):
    return 1 / np.sqrt(1 + (hz / f) ** (2 * order))


def bell(f, hz, db, octaves=1.0):
    return 10 ** (db / 20 * np.exp(-0.5 * (np.log2(f / hz) / octaves) ** 2))


def room(x, seconds, amount, dark=2500, seed=7):
    """Small synthetic room: decaying filtered noise. amount is wet level relative to dry."""
    rng = np.random.default_rng(seed)
    n = int(SR * seconds * 1.3)
    t = np.arange(n) / SR
    tail = rng.standard_normal((n, 2)) * np.exp(-6.9 * t / seconds)[:, None]
    tail[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))[:, None]
    tail = _shape(tail, lambda f: lowpass(f, dark, 1) * highpass(f, 180, 1))
    tail /= np.sqrt((tail**2).sum(0))
    delay = int(0.014 * SR)
    size = fast_size(len(x) + n)
    source = np.fft.rfft(x.mean(1), size)[:, None]
    wet = np.fft.irfft(source * np.fft.rfft(tail, size, axis=0), size, axis=0)
    out = x.copy()
    out[delay:] += amount * wet[: len(x) - delay]
    return out


def width(x, amount):
    mid, side = x.mean(1), (x[:, 0] - x[:, 1]) / 2 * amount
    return np.stack([mid + side, mid - side], axis=1)


def warm(x, drive):
    """Gentle tape-like rounding of peaks."""
    peak = np.abs(x).max() + 1e-9
    return np.tanh(drive * x / peak) / np.tanh(drive) * peak


def wobble(x, cents, seed=0):
    """Slow pitch drift of an old tape machine; `cents` is the peak deviation."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(x)) / SR
    depth = 2 ** (cents / 1200) - 1
    delay = np.zeros(len(x))
    for hz, part in ((0.43, 0.65), (0.93, 0.35)):
        delay += part * depth / (2 * np.pi * hz) * np.sin(2 * np.pi * hz * t + rng.uniform(0, 2 * np.pi))
    at = np.clip(t - delay - 0.004, 0, t[-1])
    return np.stack([np.interp(at, t, x[:, c]) for c in range(2)], axis=1)


def clear(x):
    x = _shape(width(x, 0.35), lambda f: highpass(f, 35) * lowpass(f, 9000) * bell(f, 3000, -2))
    return room(x, 0.6, 0.10, 4000)


def warm_room(x):
    x = _shape(width(x, 0.25), lambda f: highpass(f, 35) * lowpass(f, 3800) * bell(f, 220, 1.5) * bell(f, 2600, -3))
    return room(warm(x, 0.9), 0.9, 0.16, 2200)


def felt(x):
    x = _shape(width(x, 0.2), lambda f: highpass(f, 40) * lowpass(f, 1300, 1.5) * bell(f, 200, 1.5))
    return room(warm(x, 0.7), 0.5, 0.12, 1500)


def old_tape(x):
    x = _shape(width(x, 0.25), lambda f: highpass(f, 80) * lowpass(f, 2800) * bell(f, 700, 1.5))
    return room(wobble(warm(x, 1.5), 7), 1.6, 0.24, 1800)


TREATMENTS = {"clear": clear, "warm": warm_room, "felt": felt, "tape": old_tape}


def finish(x, fade=2.2):
    """Short fade at the very end so the last chord dies away instead of being cut."""
    n = int(fade * SR)
    x = x.copy()
    x[-n:] *= (np.cos(np.linspace(0, np.pi, n)) / 2 + 0.5)[:, None]
    return x
