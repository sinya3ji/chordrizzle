"""Chords, progressions and voicings. Everything is stored in C major / A minor.

Only notes of the C major scale are used, so nothing outside the scale can appear.
"""
import itertools
import math
from dataclasses import dataclass

BAR = 48  # grid steps per 4/4 bar: a 16th note is 3 steps, a beat is 12
BEAT = 12
SCALE = frozenset({0, 2, 4, 5, 7, 9, 11})


@dataclass(frozen=True)
class Chord:
    name: str
    root: int
    voicing: tuple  # pitch classes for the right hand (the root is left to the bass)
    good: frozenset  # melody pitch classes that may be held over this chord
    stable: frozenset  # pitch classes a phrase may end on
    fifth: int


def _c(name, root, voicing, good, stable):
    return Chord(name, root, tuple(voicing), frozenset(good), frozenset(stable), (root + 7) % 12)


CHORDS = {
    "Cmaj9": _c("Cmaj9", 0, (4, 7, 11, 2), (4, 7, 2, 9, 11), (4, 7, 2)),
    "C69": _c("C69", 0, (4, 7, 9, 2), (4, 7, 2, 9), (4, 7, 2)),
    "Dm9": _c("Dm9", 2, (5, 9, 0, 4), (5, 9, 0, 4, 7), (5, 9, 0)),
    "Dm7": _c("Dm7", 2, (5, 9, 0), (5, 9, 0, 4, 7), (5, 9, 0)),
    "Em7": _c("Em7", 4, (7, 11, 2), (7, 11, 2, 4, 9), (7, 11, 2)),
    "Fmaj7": _c("Fmaj7", 5, (9, 0, 4), (9, 0, 4, 7, 2), (9, 0, 4)),
    "Fmaj9": _c("Fmaj9", 5, (9, 0, 4, 7), (9, 0, 4, 7, 2), (9, 0, 7)),
    "G9sus": _c("G9sus", 7, (5, 9, 0, 2), (5, 9, 0, 2, 7), (9, 2, 7)),
    "G6": _c("G6", 7, (11, 2, 4), (11, 2, 4, 7, 9), (11, 2, 7)),
    "Am7": _c("Am7", 9, (0, 4, 7), (0, 4, 7, 2, 9), (0, 4, 7)),
    "Am9": _c("Am9", 9, (4, 7, 11), (4, 7, 2, 9, 11), (4, 7, 9)),  # open shape, no third
}
FAMILY = {"C": ("Cmaj9", "C69"), "Dm": ("Dm9", "Dm7"), "Em": ("Em7",), "F": ("Fmaj7", "Fmaj9"),
          "Gs": ("G9sus",), "G": ("G6",), "Am": ("Am7", "Am9")}

# Common, generic chord loops: one chord per bar, 2 or 4 chords. (weight, tonic, chords)
PROGRESSIONS = [
    (3, "C", ("F", "Em", "Dm", "C")), (3, "C", ("Dm", "Gs", "C", "Am")), (3, "C", ("C", "Am", "Dm", "Gs")),
    (2, "C", ("Am", "Dm", "Gs", "C")), (3, "C", ("F", "Em", "Am", "Gs")), (2, "C", ("C", "Em", "F", "Gs")),
    (2, "C", ("F", "C", "Dm", "Am")), (2, "C", ("C", "F", "Em", "Am")), (2, "C", ("F", "G", "Em", "Am")),
    (3, "Am", ("Am", "F", "C", "G")), (2, "Am", ("Am", "Em", "F", "C")), (2, "Am", ("Am", "Dm", "F", "Em")),
    (2, "Am", ("F", "Am", "Dm", "C")), (2, "Am", ("Dm", "Am", "F", "Em")),
    (2, "C", ("C", "F")), (2, "C", ("F", "Em")), (2, "Am", ("Am", "F")), (2, "Am", ("Dm", "Am")),
    (2, "C", ("Dm", "Gs")), (1, "C", ("F", "C")),
]

CHORD_LO, CHORD_HI = 50, 66
BASS_LO, BASS_HI = 40, 52


def weighted(rng, pairs):
    """pairs: [(weight, value)]"""
    total = sum(w for w, _ in pairs)
    x = rng.random() * total
    for w, v in pairs:
        x -= w
        if x < 0:
            return v
    return pairs[-1][1]


def softmax_pick(rng, scored, temperature=1.0):
    """scored: [(cost, value)], lower cost is more likely."""
    best = min(c for c, _ in scored)
    return weighted(rng, [(math.exp(-(c - best) / temperature), v) for c, v in scored])


def voicings(chord):
    """All close right-hand shapes inside the range, without semitone rubs."""
    options = []
    choices = [[p for p in range(CHORD_LO, CHORD_HI + 1) if p % 12 == pc] for pc in chord.voicing]
    for combo in itertools.product(*choices):
        v = tuple(sorted(combo))
        gaps = [b - a for a, b in zip(v, v[1:])]
        if v[-1] - v[0] > 14 or min(gaps) < 2 or max(gaps) > 9:
            continue
        if gaps[0] < 3 or sum(g == 2 for g in gaps) > 1:
            continue
        if any(b - a == 13 for a, b in itertools.combinations(v, 2)):
            continue
        options.append(v)
    return options


def movement(a, b):
    """How far the hand moves between two shapes that may differ in size."""
    return (sum(min(abs(x - y) for y in b) for x in a) / len(a)
            + sum(min(abs(x - y) for x in a) for y in b) / len(b)) / 2


def voice_loop(rng, chords):
    """Pick one shape per chord so that the loop, including its return, moves little."""
    options = [voicings(c) for c in chords]
    centre = 58
    scored = []
    for combo in itertools.product(*options):
        cost = sum(1.2 * movement(a, b) + 0.25 * abs(a[-1] - b[-1]) for a, b in zip(combo, combo[1:] + combo[:1]))
        cost += sum(0.12 * abs(sum(v) / len(v) - centre) for v in combo)
        scored.append((cost, combo))
    return softmax_pick(rng, scored, 0.6)


def bass_loop(rng, chords):
    options = [[p for p in range(BASS_LO, BASS_HI + 1) if p % 12 == c.root] for c in chords]
    scored = []
    for combo in itertools.product(*options):
        cost = sum(0.25 * abs(a - b) for a, b in zip(combo, combo[1:] + combo[:1]))
        scored.append((cost + sum(0.08 * abs(p - 45) for p in combo), combo))
    return softmax_pick(rng, scored, 0.7)
