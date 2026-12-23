"""Between plain notes and the phrase format that render/perform.py plays."""
import json

from rulegen import bass
from rulegen.mellow import Note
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


def to_phrase(item, tempo, swing, transpose, seed):
    """Playable phrase from a score. The hand shape of the last chord is read from the notes."""
    last = item["chords"][-1]
    shapes = []
    for b, name in enumerate(item["chords"]):
        if name == last:
            here = [n for n in item["notes"] if n[0] // BAR == b]
            shapes.append((len({n[2] for n in here if n[4] == "chord"}), b, sorted({n[2] for n in here if n[4] == "chord"}),
                           [n[2] for n in here if n[4] == "bass"]))
    _, _, hand, _ = max(shapes)
    bass = [s[3][0] for s in shapes if s[3]]
    meta = {"performer": "mellow", "seed": seed, "tonic": item["key"], "chords": list(item["chords"]),
            "voicings": [hand or [55, 59, 64]], "bass": [bass[-1] if bass else 45],
            "tempo": tempo, "swing": swing, "transpose": transpose}
    return {"meta": meta, "notes": sorted((Note(*n[:5]) for n in item["notes"]), key=lambda x: (x.start, x.pitch))}
