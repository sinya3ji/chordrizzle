"""Hard limits every phrase must meet. A failure means the rules need fixing."""
from .bass import BUSY, HIGH, LOW, MAX_JUMP
from .theory import BAR, CHORDS, SCALE

MAX_LEAP = 7  # semitones between neighbouring melody notes
MAX_LEAP_SHARE = 0.25  # share of melody steps larger than 4 semitones
MAX_SPAN = 14
MIN_SPAN = 5  # below this, or with fewer pitches, the line is dull
MIN_PITCHES = 4
MAX_REPEAT_SHARE = 0.34
SOUNDING = (57, 79)  # melody, as heard after transposition
LOWEST = 36
MAX_VELOCITY = 78
MAX_VELOCITY_STEP = 12


def stats(phrase, played):
    line = [n for n in phrase["notes"] if n.voice == "melody"]
    steps = [abs(b.pitch - a.pitch) for a, b in zip(line, line[1:])]
    shift = phrase["meta"]["transpose"]
    rubs, most = [], 0
    for i, a in enumerate(played):
        sounding = 1
        for b in played[:i]:
            overlap = min(a[1], b[1]) - a[0]
            if overlap > 0:
                sounding += 1
            if overlap > 0.15 and abs(a[2] - b[2]) in (1, 13):
                rubs.append((round(a[0], 2), a[2], b[2], round(overlap, 2), a[4], b[4]))
        most = max(most, sounding)
    bars_with_melody = {n.start // BAR for n in line}
    heard = sorted((t, v) for t, _, _, v, voice in played if voice == "melody")
    return {
        "off_scale": sum((p - shift) % 12 not in SCALE for _, _, p, _, _ in played),
        "leap_max": max(steps, default=0),
        "leap_share": sum(s > 4 for s in steps) / max(1, len(steps)),
        "repeat_share": sum(s == 0 for s in steps) / max(1, len(steps)),
        "span": max(n.pitch for n in line) - min(n.pitch for n in line),
        "pitches": len({n.pitch for n in line}),
        "melody_low": min(p for _, _, p, _, v in played if v == "melody"),
        "melody_high": max(p for _, _, p, _, v in played if v == "melody"),
        "lowest": min(p for _, _, p, _, _ in played),
        "velocity_max": max(v for *_, v, _ in played),
        "velocity_step": max((abs(b[1] - a[1]) for a, b in zip(heard, heard[1:])), default=0),
        "melody_notes": len(line),
        "empty_bars": 8 - len(bars_with_melody),
        "notes": len(played),
        "polyphony": most,
        "rubs": rubs,
    }


def problems(s):
    checks = {
        "note outside the scale": s["off_scale"] > 0,
        "leap too large": s["leap_max"] > MAX_LEAP,
        "too many leaps": s["leap_share"] > MAX_LEAP_SHARE,
        "melody range too wide": s["span"] > MAX_SPAN,
        "melody too static": s["span"] < MIN_SPAN or s["pitches"] < MIN_PITCHES or s["repeat_share"] > MAX_REPEAT_SHARE,
        "melody register": s["melody_low"] < SOUNDING[0] or s["melody_high"] > SOUNDING[1],
        "bass too low": s["lowest"] < LOWEST,
        "too loud": s["velocity_max"] > MAX_VELOCITY,
        "sudden loudness step": s["velocity_step"] > MAX_VELOCITY_STEP,
        "semitone rub": bool(s["rubs"]),
    }
    return [name for name, bad in checks.items() if bad]


def bass_problems(phrase, piano, bass):
    """The same kind of check for the bass line. piano, bass: played notes."""
    meta, line = phrase["meta"], phrase["bass"]
    loop = [CHORDS[c] for c in meta["chords"]]
    bars = [[n for n in line if n.start // BAR == b] for b in range(8)]
    melody = [sum(n.voice == "melody" and n.start // BAR == b for n in phrase["notes"]) for b in range(8)]
    root = lambda b: loop[b % len(loop)].root  # noqa: E731
    on_root = [n.pitch % 12 == root(n.start // BAR) for n in line] + [True]  # and the closing note
    harsh = [(round(a[0], 2), a[2], b[2]) for a, is_root in zip(bass, on_root) for b in piano
             if min(a[1], b[1]) - max(a[0], b[0]) > 0.15 and (b[2] - a[2]) % 12 in ((1,) if is_root else (1, 11))]
    jumps = [abs(b.pitch - a.pitch) for a, b in zip(line, line[1:])]
    checks = {
        "bass notes overlap": any(b[0] < a[1] for a, b in zip(bass, bass[1:])),
        "bass out of range": any(not LOW <= n[2] <= HIGH for n in bass),
        "bass jump too large": any(j > MAX_JUMP and j != 12 for j in jumps),
        "bass outside the scale": any(n.pitch % 12 not in SCALE for n in line),
        "bar does not start on the root": any(not bar or bar[0].start != b * BAR or bar[0].pitch % 12 != root(b) for b, bar in enumerate(bars)),
        "bass too busy": max(map(len, bars)) > 2 or len(line) > 12,
        "bass busy under a busy melody": any(len(bar) > 1 and m >= BUSY for bar, m in zip(bars, melody)),
        "same bass figure in every bar": len({tuple((n.start % BAR, n.dur) for n in bar) for bar in bars}) < 3,
        "bass does not end on a long root": len(bars[7]) != 1 or bars[7][0].dur != BAR,
        "bass in the piano's register": bool([n for n in piano if n[2] <= HIGH and n[4] == "bass"]) or min(n[2] for n in piano) <= max(n[2] for n in bass),
        "semitone rub with the piano": bool(harsh),
    }
    return [name for name, bad in checks.items() if bad]


def melody_problems(phrase, piano, bass):
    """Checks for melodies that lean over bar lines (versions 5 and 6), on top of problems() and
    bass_problems(). piano, bass: played notes."""
    meta = phrase["meta"]
    line = [n for n in phrase["notes"] if n.voice == "melody"]
    backing = [n for n in phrase["notes"] if n.voice != "melody"]
    chord = lambda b: CHORDS[meta["chords"][b % len(meta["chords"])]]  # noqa: E731
    count = [sum(n.start // BAR == b for n in line) for b in range(8)]
    first = 2 * next(i for i, letter in enumerate(meta["form"]) if letter != ".")
    across, wrong = [], 0
    for n in line:
        bar, after = n.start // BAR, n.start + n.dur - (n.start // BAR + 1) * BAR
        if after > 0:
            across.append(n)
        in_last_beat = n.start % BAR >= 36
        home = bar + 1 if after > 0 and (in_last_beat or 2 * after > n.dur) else bar
        wrong += n.dur >= 12 and n.pitch % 12 not in chord(home).good
    sung = [x for x in piano if x[4] == "melody"]
    # A phrase starts where the line has waited, or where a new two-bar part begins.
    early = [n for before, n in zip(line, line[1:]) if n.start % (2 * BAR) >= 2 * BAR - 12 and n.start - before.start >= 12]
    checks = {
        "melody in the opening bars": any(n.start < first * BAR for n in line),
        "melody notes overlap": any(a.start + a.dur > b.start for a, b in zip(line, line[1:])),
        "melody runs past the end": any(n.start + n.dur > 8 * BAR for n in line),
        "held note does not fit its chord": wrong > 0,
        "melody and piano strike the same key together": bool({(n.start, n.pitch) for n in line} & {(n.start, n.pitch) for n in backing}),
        "melody crowds a chord echo": any(abs(n.start - e.start) < 6 for n in line for e in backing if e.voice == "echo"),
        "melody just beside a bass note": any(0 < abs(n.start - b.start) < 6 for n in line for b in phrase["bass"] if b.start % BAR),
        "no phrase starts early": not early,
        "too few or too many notes over a bar line": not 2 <= len(across) <= 4,
        "bar without melody": meta["version"] >= 6 and min(count[first:]) == 0,
        "melody too busy": max(count) > BUSY or sum(count) > 3 * (8 - first),
        "melody notes smear": any(a[1] - b[0] > 0.2 for a, b in zip(sung, sung[1:])),
        "melody below the bass": min(x[2] for x in sung) <= max(x[2] for x in bass),
    }
    return [name for name, bad in checks.items() if bad]
