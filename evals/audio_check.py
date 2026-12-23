"""Objective checks on rendered audio. They catch broken files and sudden jumps, not taste.

Usage: python audio_check.py FILE [FILE ...]
"""
import sys

import numpy as np
import soundfile as sf

SR = 44100
LIMITS = {"peak_db": -1.0, "gap_s": 1.5, "jump_db": 12.0, "accent_db": 6.0, "balance_db": 2.5, "dc": 0.002}


def ear(x):
    """Mono-sum energy with less weight on deep bass, like loudness meters."""
    n = len(x)
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1e-3)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * (1 / np.sqrt(1 + (100 / f) ** 4))[:, None], n, axis=0)


def envelope_db(x, hop=0.05):
    h = int(hop * SR)
    y = ear(x)[: len(x) // h * h].reshape(-1, h, 2)
    return 10 * np.log10((y**2).mean((1, 2)) + 1e-10)


def attacks(env):
    """Level of each attack: local maxima that rise at least 3 dB above the 150 ms before."""
    return np.array([env[i] for i in range(3, len(env) - 1)
                     if env[i] >= env[i + 1] and env[i] > env[i - 1] and env[i] - env[i - 3 : i].min() > 3])


def check(path):
    return check_audio(*sf.read(path, dtype="float64", always_2d=True))


def check_audio(x, sr=SR):
    env = envelope_db(x)
    body = env[: -int(4 / 0.05)]  # the last chord is meant to die away
    typical = np.percentile(body, 75)
    quiet = body < typical - 35
    run = longest = 0
    for q in quiet:
        run = run + 1 if q else 0
        longest = max(longest, run)
    jumps = [(env[i] - env[max(0, i - 50) : i - 1].max(), i * 0.05) for i in range(30, len(env))]
    jump, at = max(jumps)
    loud = attacks(env)
    accent = loud.max() - np.percentile(loud, 75)  # one attack much louder than the other strong ones
    side = 10 * np.log10((x[:, 0] ** 2).sum() / (x[:, 1] ** 2).sum())
    r = {"sr": sr, "channels": x.shape[1], "seconds": len(x) / sr, "finite": bool(np.isfinite(x).all()),
         "peak_db": 20 * np.log10(np.abs(x).max() + 1e-12), "clipped": int((np.abs(x) >= 0.999).sum()),
         "gap_s": longest * 0.05, "jump_db": jump, "jump_at": at, "accent_db": accent, "balance_db": side, "dc": float(np.abs(x.mean(0)).max())}
    r["problems"] = [k for k, limit in LIMITS.items() if abs(r[k]) > limit and k != "peak_db"]
    r["problems"] += ["peak_db"] if r["peak_db"] > LIMITS["peak_db"] else []
    r["problems"] += [k for k, bad in (("sr", sr != SR), ("finite", not r["finite"]), ("clipped", r["clipped"])) if bad]
    return r


if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        r = check(p)
        bad += bool(r["problems"])
        print(f"{p.split('/')[-1]:18s} {r['seconds']:.1f}s peak {r['peak_db']:.1f} jump {r['jump_db']:+.1f}@{r['jump_at']:.1f}s "
              f"accent {r['accent_db']:+.1f} gap {r['gap_s']:.2f} L-R {r['balance_db']:+.1f} {r['problems'] or 'ok'}")
    print("files with problems:", bad)
