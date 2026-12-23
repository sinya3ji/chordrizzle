"""Turn grid notes into played notes: swing, small timing drift, pedal, and a soft close.

These details are added by code after the notes exist, so rules and model are performed
in exactly the same way and can be compared by their notes alone.
"""
import random

from rulegen import theory
from rulegen.bass import HIGH, LOW
from rulegen.theory import BAR, BEAT, CHORDS


def length(phrase):
    """Grid steps of the written bars: eight, unless the phrase says otherwise."""
    return phrase["meta"].get("bars", 8) * BAR


class Drift:
    """1/f-like timing drift: neighbouring notes drift together, as people do."""

    def __init__(self, rng, sd, layers=5):
        self.rng, self.layers, self.sd, self.count = rng, layers, sd, 0
        self.values = [rng.gauss(0, 1) for _ in range(layers)]

    def next(self):
        self.count += 1
        for k in range(self.layers):
            if self.count % (1 << k) == 0:
                self.values[k] = self.rng.gauss(0, 1)
        return self.sd * max(-2.5, min(2.5, sum(self.values) / self.layers**0.5))


def closing_chord(phrase):
    """If the loop does not end at home, add one quiet home chord after the last bar."""
    meta = phrase["meta"]
    last = CHORDS[meta["chords"][-1]]
    home = CHORDS["Cmaj9"] if meta["tonic"] == "C" else CHORDS["Am7"]
    if last.root == home.root:
        return []
    shape = meta["voicings"][-1]
    options = theory.voicings(home)
    voicing = min(options, key=lambda v: theory.movement(shape, v))
    bass = min((p for p in range(theory.BASS_LO, theory.BASS_HI + 1) if p % 12 == home.root),
               key=lambda p: abs(p - meta["bass"][-1]))
    line = [n for n in phrase["notes"] if n.voice == "melody"]
    final = line[-1].pitch
    tops = [p for p in range(final - 4, final + 5) if p % 12 in home.stable and p > voicing[-1] + 1]
    end = length(phrase)
    low = [] if "bass" in phrase else [(end, BAR, bass, 36, "bass")]  # a bass player takes this note
    out = low + [(end, BAR, p, 30, "chord") for p in voicing]
    if tops:
        out.append((end, BAR, min(tops, key=lambda p: (abs(p - final), p)), line[-1].vel - 6, "melody"))
    return out


def timing(phrase):
    """What piano and bass share: the piano notes with the closing chord, tempo, swing and drift."""
    meta = phrase["meta"]
    rng = random.Random(f"perform-{meta['performer']}-{meta['seed']}")
    notes = [(n.start, n.dur, n.pitch, n.vel, n.voice) for n in phrase["notes"]] + closing_chord(phrase)
    total = length(phrase)
    end_grid = total + BAR if any(n[0] >= total for n in notes) else total
    step = 60 / meta["tempo"] / BEAT

    def clock(g):
        """Grid position to seconds, slowing down slightly over the last bar of the phrase."""
        whole = total - BAR
        t = min(g, whole) * step
        if g > whole:
            x = g - whole
            t += (x + 0.10 * min(x, BAR) ** 2 / (2 * BAR) + 0.10 * max(0, x - BAR)) * step
        return t

    def swung(g):
        inside = g % 6
        return g + (meta["swing"] - 0.5) * 6 if inside == 3 else g

    drift = Drift(rng, 0.008)
    slots = {g: drift.next() for g in sorted({n[0] for n in notes})}
    return rng, notes, end_grid, clock, swung, slots


def perform(phrase, tail=2.6):
    """Returns (played piano notes [(start_s, end_s, pitch, velocity, voice)], total seconds)."""
    meta = phrase["meta"]
    rng, notes, end_grid, clock, swung, slots = timing(phrase)
    played = []
    for start in sorted(slots):
        group = sorted((n for n in notes if n[0] == start), key=lambda n: n[2])
        t0 = max(0.0, clock(swung(start)) + slots[start])
        chord = [n for n in group if n[4] in ("bass", "chord", "echo")]
        closing = start >= length(phrase)
        roll = rng.uniform(0.018, 0.032) if len(chord) >= 4 else rng.uniform(0.006, 0.014)
        roll = 0.055 if closing else roll
        for k, n in enumerate(chord):
            played.append([t0 + k * roll, n])
        for n in group:
            if n[4] == "melody":  # sits a touch behind, never ahead of the chord
                played.append([t0 + (len(chord) * roll * (1.0 if closing else 0.6) if chord else 0) + rng.uniform(0.004, 0.014), n])
    # Pedal: chord tones ring until the harmony changes, melody notes overlap slightly.
    total_end = clock(end_grid)
    out = []
    line = sorted((t, n) for t, n in played if n[4] == "melody")
    for t, (start, dur, pitch, vel, voice) in played:
        change = (start // BAR + 1) * BAR
        later = [x for x, _ in line if x > t + 0.02] if voice == "melody" else []
        if change >= end_grid and not later:
            end = total_end + 0.8
        elif voice == "melody":
            end = clock(start + dur) + 0.08
            if later:
                end = min(max(end, min(later[0] + 0.05, end + 0.25)), later[0] + 0.12)
        else:
            end = clock(change) + 0.03
        out.append([t, end, pitch + meta["transpose"], max(20, min(78, vel + max(-2, min(2, round(rng.gauss(0, 1.0)))))), voice])
    out.sort()
    for i, a in enumerate(out):  # a repeated key must be released before it is struck again
        for b in out[i + 1 :]:
            if b[2] == a[2] and b[0] < a[1]:
                a[1] = max(a[0] + 0.05, b[0] - 0.02)
                break
    return [tuple(x) for x in out], total_end + 0.8 + tail


def perform_bass(phrase):
    """Played bass notes, same format as perform(). One note at a time, on the piano's own beat."""
    meta = phrase["meta"]
    _, _, end_grid, clock, swung, slots = timing(phrase)
    notes = [(n.start, n.dur, n.pitch, n.vel) for n in phrase["bass"]]
    if end_grid > length(phrase):  # the closing chord goes home, and the bass with it
        home = 0 if meta["tonic"] == "C" else 9
        near = [p for p in meta["bass_roots"] if p % 12 == home]
        options = near or [p for p in range(LOW - meta["transpose"], HIGH - meta["transpose"] + 1) if p % 12 == home]
        notes.append((length(phrase), BAR, min(options, key=lambda p: abs(p - notes[-1][2])), notes[-1][3] - 3))
    starts = []
    for g, *_ in notes:  # where the piano plays too, use its timing; elsewhere drift along with it
        slot = max((s for s in slots if s <= g), default=min(slots))
        starts.append(max(0.0, clock(swung(g)) + slots[slot]) + 0.004)
    out = []
    for i, (g, dur, pitch, vel) in enumerate(notes):
        end = clock(end_grid) + 0.8 if i == len(notes) - 1 else min(clock(swung(g + dur)), starts[i + 1] - 0.005)
        out.append((starts[i], end, pitch + meta["transpose"], vel, "bass"))
    return out
