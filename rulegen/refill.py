"""Rewrite some bars in the middle of a phrase with the rules, keeping everything around them.

The new bars use the same chords, hand shapes and accompaniment patterns. The melody is drawn
again: a fresh rhythm cell for each two-bar unit, and pitches from the same model as in melody.py,
joined to the notes on both sides. A bass line keeps its roots and gets new extra notes that suit
the new melody. The ending of a phrase (the last two bars) is not written again, only left out.
"""
import random

from .bass import rewrite_bass, roots_clear
from .limits import MAX_LEAP
from .mellow import BARS, BREATH, PATTERNS, RULES, Note, comp_bar
from .melody import CELLS, CONTOURS, Slot, melody_ok, sample_line
from .theory import BAR, CHORDS


def refill(phrase, first, last, seed, tries=200):
    """Write bars first..last-1 again. Returns (new phrase, tries used)."""
    meta = phrase["meta"]
    rules = RULES[meta["version"]]
    if "backing" in rules:
        raise ValueError("versions 5 and 6 fit their melody to a finished backing and cannot be refilled")
    rng = random.Random(f"refill-{meta['seed']}-{first}-{last}-{seed}")
    n = len(meta["chords"])
    bars = [(CHORDS[meta["chords"][b % n]], tuple(meta["voicings"][b % n]), meta["bass"][b % n]) for b in range(BARS)]
    inside = lambda start: first * BAR <= start < last * BAR  # noqa: E731
    line = sorted((x.start, x.dur, x.pitch) for x in phrase["notes"] if x.voice == "melody")
    before = [x for x in line if x[0] < first * BAR]
    after = [x for x in line if x[0] >= last * BAR]
    for attempt in range(1, tries + 1):
        slots = []
        for unit in range(first // 2, (last + 1) // 2):
            letter = meta["form"][unit]
            cell = rng.choice(CELLS) if letter in "AB" else ()
            shape = CONTOURS[rng.choice(rules["shapes"][letter])] if cell else None
            for k, (start, dur) in enumerate(cell):
                if inside(unit * 2 * BAR + start):
                    target = meta["centre"] + shape(k / (len(cell) - 1)) + rng.gauss(0, 0.8)
                    slots.append(Slot(unit * 2 * BAR + start, dur, target, last=k == len(cell) - 1))
        if before:  # a note held over the edge keeps its place
            slots = [s for s in slots if s.start >= before[-1][0] + before[-1][1]]
        new = []
        if slots:
            if after:
                slots[-1].dur = min(slots[-1].dur, after[0][0] - slots[-1].start)
            pitches = sample_line(rng, slots, bars, before[-1][2] if before else None)
            new = [(s.start, s.dur, p) for s, p in zip(slots, pitches)]
        whole = before + new + after
        joined = not (new and after) or abs(after[0][2] - new[-1][2]) <= MAX_LEAP
        if not (new and joined and melody_ok(whole)) or ("bass" in phrase and not roots_clear(whole, bars)):
            continue
        onsets = [m[0] for m in whole]
        notes = [x for x in phrase["notes"] if not inside(x.start)]
        for b in range(first, last):
            pattern = BREATH if b == BARS - 1 else PATTERNS[meta["pattern"] if b % 4 < 2 else meta["pattern_2"]]
            notes += comp_bar(b, pattern, *bars[b], onsets, rules["touch"])
        top, low = max(m[2] for m in line), min(m[2] for m in line)
        for start, dur, pitch in new:
            arc = 4 * max(0.0, min(1.0, (pitch - low) / max(1, top - low)))
            notes.append(Note(start, dur, pitch, int(round(rules["touch"]["melody"] + arc + (-2 if dur <= 6 else 0))), "melody"))
        taken = {(m[0], m[2]) for m in whole}
        notes = [x for x in notes if x.voice == "melody" or (x.start, x.pitch) not in taken]
        if "bass" not in phrase:
            return {**phrase, "notes": sorted(notes, key=lambda x: (x.start, x.pitch))}, attempt
        notes = sorted((x for x in notes if x.voice != "bass"), key=lambda x: (x.start, x.pitch))
        found = rewrite_bass(rng, bars, meta["bass_roots"], meta["bass_moves"],
                             [(x.start, x.dur, x.pitch, x.voice) for x in notes], meta["transpose"], first, last)
        if found:
            low_notes = [Note(at, dur, p, rules["bass_line"] + dv + rng.choice([-1, 0, 1]), "bass") for at, dur, p, dv in found[0]]
            kept = [x for x in phrase["bass"] if not inside(x.start)]
            return {"meta": {**meta, "bass_moves": found[1]}, "notes": notes,
                    "bass": sorted(kept + low_notes, key=lambda x: x.start)}, attempt
    raise RuntimeError("no filling within the limits")
