"""Between plain notes and the phrase format that render/perform.py plays."""
import json

from rulegen import bass
from rulegen.mellow import Note, open_keys
from rulegen.theory import BAR


def read(path):
    with open(path) as f:
        return [json.loads(x) for x in f]


def score(phrase):
    """What the model learns: chords per bar, key, and notes. Tempo, swing and drift stay outside.

    With a bass line every note also carries its instrument (0 piano, 1 bass)."""
    loop = phrase["meta"]["chords"]
    notes = sorted((n.start, n.dur, n.pitch, n.vel, n.voice) for n in phrase["notes"])
    if "bass" in phrase:
        notes = sorted([(*n, 0) for n in notes] + [(n.start, n.dur, n.pitch, n.vel, n.voice, bass.INSTRUMENT) for n in phrase["bass"]])
    return {"key": phrase["meta"]["tonic"], "chords": [loop[b % len(loop)] for b in range(8)],
            "notes": notes}


def player(note):
    """Who plays a note of a score: 0 piano, 1 bass."""
    return note[5] if len(note) > 5 else 0


def to_phrase(item, tempo, swing, transpose, seed):
    """Playable phrase from a score. The hand shape of the last chord is read from the notes.

    Notes of the second instrument become the bass line; without any, the phrase is for piano alone."""
    last = item["chords"][-1]
    line = sorted((Note(*n[:5]) for n in item["notes"] if player(n) == bass.INSTRUMENT), key=lambda x: (x.start, x.pitch))
    item = {**item, "notes": [n for n in item["notes"] if player(n) == 0]}
    shapes = []
    for b, name in enumerate(item["chords"]):
        if name == last:
            here = [n for n in item["notes"] if n[0] // BAR == b]
            shapes.append((len({n[2] for n in here if n[4] == "chord"}), b, sorted({n[2] for n in here if n[4] == "chord"}),
                           [n[2] for n in here if n[4] == "bass"]))
    _, _, hand, _ = max(shapes)
    low = [s[3][0] for s in shapes if s[3]]
    meta = {"performer": "mellow", "seed": seed, "tonic": item["key"], "chords": list(item["chords"]),
            "voicings": [hand or [55, 59, 64]], "bass": [low[-1] if low else 45],
            "tempo": tempo, "swing": swing, "transpose": transpose}
    phrase = {"meta": meta, "notes": sorted((Note(*n[:5]) for n in item["notes"]), key=lambda x: (x.start, x.pitch))}
    if line:
        meta["bass_roots"] = [x.pitch for x in line if x.start % BAR == 0]
        phrase["bass"] = line
    return phrase


def fit_transpose(notes, wanted):
    """The transposition closest to `wanted` at which every part stays in its range, or None.

    A model writes in C or A minor and does not know how far the phrase will be moved."""
    top = [n[2] for n in notes if player(n) == 0 and n[4] == "melody"]
    hand = [n[2] for n in notes if player(n) == 0 and n[4] in ("chord", "echo")]
    low = [n[2] for n in notes if player(n) == bass.INSTRUMENT]
    if not top or not hand:
        return None
    keys = [t for t in open_keys(max(top), min(top), min(hand)) if all(bass.LOW <= p + t <= bass.HIGH for p in low)]
    return min(keys, key=lambda t: (abs(t - wanted), t), default=None)
