"""A bass player next to the piano: one note at a time, long roots, few extra notes.

Every bar starts on the root of its chord. Some bars add one more note: the root again, the
fifth, the octave, or a scale step that leads into the next chord. Bars in which the melody is
busy get no extra note.
"""
import itertools

from .theory import BAR, SCALE, softmax_pick, weighted

INSTRUMENT = 1  # id in the token format; the piano is 0
LOW, HIGH = 26, 41  # as heard, after transposition
ROOT_HIGH, CENTRE = 39, 31
BUSY = 4  # this many melody notes in a bar leave no room for an extra bass note
CHANCE = {0: 0.65, 1: 0.6, 2: 0.45, 3: 0.2}  # of an extra note, by melody notes in the bar
EXTRAS = [  # (weight, start, what)
    (3, 30, "root"), (3, 30, "fifth"), (2, 24, "fifth"), (1, 24, "octave"), (1, 30, "octave"),
    (1, 36, "fifth"), (2, 36, "step"), (2, 42, "step"),
]
MAX_STEPS = 2  # leading notes per phrase
MAX_JUMP = 10  # semitones to the next note; only the octave above a root is wider


def root_line(rng, loop, transpose):
    """One octave per chord, so that the loop, including its return, moves little and stays low."""
    options = [[p for p in range(LOW - transpose, ROOT_HIGH - transpose + 1) if p % 12 == c.root] for c in loop]
    scored = [(sum(0.25 * abs(a - b) + 3 * (abs(a - b) > 7) + 9 * (abs(a - b) > MAX_JUMP) for a, b in zip(line, line[1:] + line[:1]))
               + sum(0.12 * abs(p + transpose - CENTRE) for p in line), line) for line in itertools.product(*options)]
    return softmax_pick(rng, scored, 0.3)


def rubs(pitch, start, end, others, root=False):
    """True if a sounding note is a semitone away in any octave. others: (start, end, pitch).

    Above a root the major seventh belongs to the chord; a semitone above the bass never does."""
    bad = (1,) if root else (1, 11)
    return any(min(end, e) > max(start, s) and (p - pitch) % 12 in bad for s, e, p in others)


def ringing(notes):
    """Grid spans of the piano notes (start, dur, pitch, voice) as the pedal lets them sound."""
    return [(s, s + d + 4 if voice == "melody" else (s // BAR + 1) * BAR, p) for s, d, p, voice in notes]


def roots_clear(melody, bars):
    """No melody note a semitone above the root the bass holds in that bar."""
    held = ringing([(*m, "melody") for m in melody])
    return not any(rubs(chord.root, b * BAR, (b + 1) * BAR, held, root=True) for b, (chord, _, _) in enumerate(bars))


def extra_pitch(what, chord, root, following, transpose):
    low, high = LOW - transpose, HIGH - transpose
    if what == "root":
        return root
    if what == "octave":
        return root + 12 if root + 12 <= high else None
    if what == "fifth":
        options = [p for p in (root - 5, root + 7) if p % 12 == chord.fifth and low <= p <= high]
        return min(options, key=lambda p: abs(p - following), default=None)
    if abs(following - root) < 3:  # "step": the scale note next to the coming root, on the way there
        return None
    side = -1 if following > root else 1
    return next(following + side * d for d in (1, 2) if (following + side * d) % 12 in SCALE)


def draw(rng, bars, roots, melody, held, transpose):
    """Returns (notes, moves); notes are (start, dur, pitch, level), level 0 for the root on the beat."""
    notes, moves = [], []
    for b, (chord, _, _) in enumerate(bars):
        at, root = b * BAR, roots[b % len(roots)]
        onsets = [m[0] - at for m in melody if at <= m[0] < at + BAR]
        choice = None
        if b < len(bars) - 1 and rng.random() < CHANCE.get(len(onsets), 0):
            options = []
            for weight, start, what in EXTRAS:
                following = roots[(b + 1) % len(roots)]
                pitch = extra_pitch(what, chord, root, following, transpose)
                if pitch is None or abs(pitch - following) > MAX_JUMP:
                    continue
                near = any(0 < abs(start - m) < 6 for m in onsets)  # with the melody or clear of it
                if not near and not rubs(pitch, at + start, at + BAR, held, what in ("root", "octave")):
                    options.append((weight, (start, what, pitch)))
            choice = weighted(rng, options) if options else None
        if choice:
            start, what, pitch = choice
            notes += [(at, start, root, 0), (at + start, BAR - start, pitch, -5 if what == "step" else -3)]
            moves.append(f"{what}@{start}")
        else:  # the last bar always rings; some others leave the end of the bar empty
            short = b < len(bars) - 1 and rng.random() < 0.45
            notes.append((at, 36 if short else BAR, root, 0))
            moves.append("short" if short else "long")
    return notes, moves


def moves_ok(moves):
    extra = ["@" in m for m in moves]
    rhythms = {m.split("@")[-1] for m in moves}
    return (len(rhythms) >= 3 and 2 <= sum(extra) <= 4 and any(extra[:4]) and any(extra[4:])
            and not any(all(extra[i : i + 3]) for i in range(len(extra) - 2))
            and not any(a == b and "@" in a for a, b in zip(moves, moves[1:]))
            and sum(m.startswith("step") for m in moves) <= MAX_STEPS)


def rewrite_bass(rng, bars, roots, moves, piano, transpose, first, last, tries=300):
    """New notes for bars first..last-1 under a new melody. moves: those of the whole old line.

    The roots stay, so the bars around them still lead where they did. Returns (notes, all moves) or None."""
    melody, held = [n for n in piano if n[3] == "melody"], ringing(piano)
    for _ in range(tries):
        notes, new = draw(rng, bars, roots, melody, held, transpose)
        whole = list(moves[:first]) + new[first:last] + list(moves[last:])
        if moves_ok(whole):
            return [n for n in notes if first * BAR <= n[0] < last * BAR], whole
    return None


def write_bass(rng, bars, loop, piano, transpose, tries=300):
    """bars: 8 x (chord, voicing, piano bass). piano: (start, dur, pitch, voice). Pitches in the stored key."""
    roots = root_line(rng, loop, transpose)
    melody, held = [n for n in piano if n[3] == "melody"], ringing(piano)
    for attempt in range(1, tries + 1):
        notes, moves = draw(rng, bars, roots, melody, held, transpose)
        if moves_ok(moves):
            return notes, {"bass_roots": list(roots), "bass_moves": moves, "bass_tries": attempt}
    raise RuntimeError("no bass line within the limits")
