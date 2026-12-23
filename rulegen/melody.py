"""Sparse, singable top line.

Rhythm comes from short hand-written two-bar cells. Pitches are drawn from a
probability model over the whole phrase (forward filtering, backward sampling), so the
line knows where it is going instead of wandering note by note.
"""
import math

from .theory import BAR, BEAT, SCALE, weighted

LO, HI = 62, 76
MAX_LEAP = 7
INF = 1e9
PITCHES = [p for p in range(LO, HI + 1) if p % 12 in SCALE]

# (start, duration) in grid steps, two bars = 96 steps
CELLS = [
    ((6, 6), (12, 6), (18, 24), (54, 6), (60, 24)),
    ((0, 12), (12, 6), (18, 24), (60, 6), (66, 24)),
    ((12, 6), (18, 6), (24, 18), (42, 36)),
    ((6, 12), (18, 12), (30, 12), (42, 42)),
    ((0, 18), (18, 6), (24, 24), (48, 36)),
    ((24, 6), (30, 6), (36, 6), (42, 36)),
    ((0, 9), (9, 9), (18, 24), (66, 24)),
    ((12, 12), (24, 12), (36, 12), (48, 36)),
    ((6, 6), (12, 12), (30, 6), (36, 12), (54, 36)),
    ((0, 30), (30, 6), (36, 12), (48, 36)),
    ((18, 6), (24, 6), (30, 18), (60, 6), (66, 24)),
    ((0, 6), (6, 6), (12, 30), (54, 6), (60, 30)),
    ((24, 24), (48, 12), (60, 30)),
    ((12, 6), (18, 3), (21, 9), (30, 18), (54, 36)),
]
ENDINGS = [
    ((6, 6), (12, 6), (18, 24), (48, 42)),
    ((0, 12), (12, 12), (24, 24), (48, 42)),
    ((12, 6), (18, 6), (24, 18), (42, 48)),
    ((24, 12), (36, 12), (48, 42)),
    ((6, 12), (18, 30), (54, 36)),
]
# Notes in both bars, a beat or two apart, instead of one burst and a long wait.
SPREAD_CELLS = [
    ((0, 18), (18, 12), (36, 12), (54, 18), (72, 18)),
    ((6, 12), (18, 18), (42, 18), (60, 12), (72, 18)),
    ((12, 6), (18, 18), (36, 12), (48, 24), (78, 12)),
    ((0, 12), (12, 18), (36, 18), (54, 6), (60, 12), (72, 18)),
    ((6, 6), (12, 24), (36, 12), (48, 18), (66, 6), (72, 18)),
    ((0, 24), (24, 12), (36, 18), (54, 18), (78, 12)),
    ((12, 12), (24, 18), (48, 18), (66, 12), (78, 12)),
    ((0, 6), (6, 18), (24, 18), (48, 6), (54, 18), (72, 18)),
    ((6, 18), (24, 6), (30, 18), (54, 12), (66, 24)),
    ((0, 12), (18, 18), (42, 18), (60, 6), (66, 24)),
    ((12, 6), (18, 6), (24, 24), (48, 12), (60, 12), (72, 18)),
    ((0, 18), (24, 12), (48, 18), (66, 24)),
]
SPREAD_ENDINGS = [
    ((0, 12), (12, 12), (36, 12), (48, 12), (60, 30)),
    ((6, 6), (12, 24), (36, 12), (48, 18), (66, 24)),
    ((0, 18), (18, 18), (42, 12), (54, 36)),
    ((12, 12), (24, 18), (48, 12), (60, 30)),
    ((0, 12), (18, 18), (36, 12), (48, 18), (66, 24)),
]
LEANS = [(2, 6), (1, 12)]  # (weight, steps): how far a note comes before its bar line
LEAN_CHANCE = 0.5
ECHOES = [(), ((12, 36),), ((0, 36),), ((18, 30),)]
# Two bars per letter. A and B are phrases, E is the ending, "." is (almost) only chords.
FORMS = [(5, "ABAE"), (3, "A.AE"), (2, ".ABE"), (1, "AB.E")]
SPARSE_START = [(3, ".ABE"), (2, "A.AE")]  # two of the first four bars are left to the chords
CONTOURS = {
    "arch": lambda t: 5.0 * math.sin(math.pi * t) - 2.0,
    "fall": lambda t: 4.0 - 7.0 * t,
    "rise": lambda t: -3.0 + 6.0 * t,
    "wave": lambda t: 3.0 * math.sin(2 * math.pi * t),
    "dip": lambda t: 2.0 - 5.0 * math.sin(math.pi * t),
    "level": lambda t: 0.0,
}


class Slot:
    __slots__ = ("start", "dur", "target", "copy", "last", "ahead")

    def __init__(self, start, dur, target, copy=None, last=False, ahead=False):
        self.start, self.dur, self.target, self.copy, self.last = start, dur, target, copy, last
        self.ahead = ahead  # belongs to the chord of the next bar


def lean(rng, parts):
    """Start some notes before their bar line and hold them across it.

    parts: [[(start, dur)]] per two bars, in steps from the beginning. Only the first note of
    a bar can lean, up to a beat ahead of the bar line, and it still ends where it did. The
    very first note stays: the opening bars belong to the chords."""
    parts = [list(part) for part in parts]
    order = [(i, k) for i, part in enumerate(parts) for k in range(len(part))]
    for (i, k), (h, j) in zip(order[1:], order):
        start, dur = parts[i][k]
        before, held = parts[h][j]
        line = start // BAR * BAR
        if start - line > BEAT or before >= line or rng.random() >= LEAN_CHANCE:
            continue
        new = line - weighted(rng, LEANS)
        room = new - before - (6 if k == 0 else 0)  # a new phrase starts after a short breath
        if room < 6:
            continue
        parts[h][j] = (before, min(held, room))
        parts[i][k] = (new, start + dur - new)
    return parts


def interval_cost(d, gap):
    size = abs(d)
    table = {0: 1.9, 1: 0.3, 2: 0.0, 3: 0.2, 4: 0.7, 5: 1.9, 7: 3.8}
    if size not in table or size > MAX_LEAP:
        return INF
    return table[size] * (0.6 if gap > 18 else 1.0)


def triple_cost(a, b, c):
    first, second = b - a, c - b
    cost = 0.0
    if first == 0 and second == 0:
        cost += 3.0
    if a == c and b != a:
        cost += 0.7  # avoid see-saw figures
    if abs(first) >= 5:
        if abs(second) >= 5:
            cost += 5.0
        elif first * second > 0:
            cost += 3.0
        elif second != 0:
            cost -= 0.5
    return cost


def chord_bar(start, dur):
    """The bar whose chord a note belongs to: the next one for notes that start in the last beat
    and are held across the bar line, otherwise the one it is mostly heard with."""
    first = start // BAR
    over = start + dur - (first + 1) * BAR
    return first + 1 if over > 0 and (over * 2 > dur or start % BAR >= BAR - BEAT) else first


def unary_cost(slot, p, bars):
    """bars: list of (chord, voicing, bass) per bar."""
    end = slot.start + slot.dur
    first = slot.start // BAR
    # A note tied over the bar line belongs to the chord it is mostly heard with.
    over = max(0, end - (first + 1) * BAR)
    index = first + 1 if (slot.ahead or over * 2 > slot.dur) and first + 1 < len(bars) else first
    chord, voicing, _ = bars[index]
    pc = p % 12
    long = slot.dur >= 12
    cost = 0.09 * (p - slot.target) ** 2
    if pc not in chord.good:
        cost += 7.0 if long else 2.0
    if index != first and pc not in bars[first][0].good:
        cost += 2.0
    if slot.last and pc not in chord.stable:
        cost += 5.0
    rub = {*voicing, *bars[first][1], bars[first][2]}
    if end + 6 > (first + 1) * BAR and first + 1 < len(bars):  # rings into the next chord
        rub |= {*bars[first + 1][1], bars[first + 1][2]}
    if any(p - q in (1, -1, 13, -13) for q in rub):
        cost += INF
    for q in voicing:
        d = p - q
        if d in (1, -1, 13, -13):
            continue
        if d == 0:
            cost += 1.5
        elif d < 0:
            cost += 2.5
        elif d == 2 and long:
            cost += 0.6
    return cost


def sample_line(rng, slots, bars, before=None, temperature=1.0):
    """Draw pitches for the slots. `before`: previous pitch, if any."""
    n = len(PITCHES)
    unary = []
    for s in slots:
        row = [unary_cost(s, p, bars) for p in PITCHES]
        if s.copy is not None:
            row = [c + (0.0 if p == s.copy else 3.5) for c, p in zip(row, PITCHES)]
        unary.append(row)

    def w(cost):
        return math.exp(-cost / temperature) if cost < INF / 2 else 0.0

    first = [w(unary[0][i] + (interval_cost(PITCHES[i] - before, 24) if before is not None else 0)) for i in range(n)]
    if len(slots) == 1:
        return [PITCHES[weighted(rng, list(zip(first, range(n))))]]
    gap = slots[1].start - slots[0].start
    pair = [[first[i] * w(unary[1][j] + interval_cost(PITCHES[j] - PITCHES[i], gap)) for j in range(n)] for i in range(n)]
    history = [pair]
    for k in range(2, len(slots)):
        gap = slots[k].start - slots[k - 1].start
        new = [[0.0] * n for _ in range(n)]
        for j in range(n):
            for m in range(n):
                step = w(unary[k][m] + interval_cost(PITCHES[m] - PITCHES[j], gap))
                if step:
                    new[j][m] = step * sum(
                        history[-1][i][j] * w(triple_cost(PITCHES[i], PITCHES[j], PITCHES[m])) for i in range(n))
        history.append(new)
    flat = [(history[-1][i][j], (i, j)) for i in range(n) for j in range(n)]
    i, j = weighted(rng, flat)
    line = [j, i]
    for k in range(len(slots) - 1, 1, -1):
        prev = history[k - 2]
        c = weighted(rng, [(prev[a][line[-1]] * w(triple_cost(PITCHES[a], PITCHES[line[-1]], PITCHES[line[-2]])), a)
                           for a in range(n)])
        line.append(c)
    return [PITCHES[x] for x in reversed(line)]


def melody_ok(notes):
    """Musical limits on the line itself: no big or frequent leaps, and not a monotone."""
    pitches = [n[2] for n in notes]
    steps = [abs(b - a) for a, b in zip(pitches, pitches[1:])]
    return (max(steps) <= MAX_LEAP and sum(s > 4 for s in steps) <= 0.2 * len(steps)
            and sum(s == 0 for s in steps) <= 0.3 * len(steps)
            and 5 <= max(pitches) - min(pitches) <= 12 and len(set(pitches)) >= 4)


def write_melody(rng, bars, shapes, forms, tries=200, also=None, flow=None):
    """Redraw until the line meets the limits. Same rule for every seed; tries are recorded.

    `also`: one more condition on the line, if any. `flow`: see draw_melody."""
    for attempt in range(1, tries + 1):
        notes, info = draw_melody(rng, bars, shapes, forms, flow)
        if notes and melody_ok(notes) and (also is None or also(notes)):
            return notes, {**info, "melody_tries": attempt}
    raise RuntimeError("no melody within the limits")


def draw_melody(rng, bars, shape_choices, forms, flow=None):
    """shape_choices: contours allowed for phrase A and phrase B. forms: weighted phrase orders.

    bars: 8 x (chord, voicing, bass). Returns (notes, info); notes are (start, dur, pitch).
    flow: None, or a dict: "spread" picks cells with notes in both bars, and "fits" is a test of
    the rhythm after notes were moved ahead of their bar lines, given [[(start, dur)]] per two
    bars. Without a fitting rhythm the notes are None."""
    cells, endings = (SPREAD_CELLS, SPREAD_ENDINGS) if flow and flow["spread"] else (CELLS, ENDINGS)
    form = weighted(rng, forms)
    centre = rng.choice([66, 67, 68, 69, 70])
    cell_a = rng.choice(cells)
    cell_b = cell_a if rng.random() < 0.45 else rng.choice(cells)
    rhythm = {"A": cell_a, "B": cell_b, "E": rng.choice(endings), ".": rng.choice(ECHOES)}
    if form[0] == ".":
        rhythm["."] = ()
    shapes = {"A": rng.choice(shape_choices["A"]), "B": rng.choice(shape_choices["B"]),
              "E": rng.choice(["fall", "fall", "arch"]), ".": "level"}
    landing = rng.choice([64, 67, 67, 69, 71, 72])
    parts = [[(part * 2 * BAR + start, dur) for start, dur in rhythm[letter]] for part, letter in enumerate(form)]
    if flow:
        parts = lean(rng, parts)
        if not flow["fits"](parts):
            return None, None
    notes, played_a = [], None
    for letter, cell in zip(form, parts):
        if not cell:
            continue
        slots = []
        for k, (start, dur) in enumerate(cell):
            t = k / max(1, len(cell) - 1)
            copy = played_a[k] if letter == "A" and played_a else None
            slots.append(Slot(start, dur, centre + CONTOURS[shapes[letter]](t) + rng.gauss(0, 0.8), copy,
                              last=k == len(cell) - 1, ahead=bool(flow) and chord_bar(start, dur) > start // BAR))
        if letter == "E":
            slots[-1].target = landing
        before = notes[-1][2] if notes else None
        line = sample_line(rng, slots, bars, before)
        if letter == "A" and played_a is None:
            played_a = line
        notes += [(s.start, s.dur, p) for s, p in zip(slots, line)]
    info = {"form": form, "cell_a": cells.index(cell_a), "cell_b": cells.index(cell_b),
            "ending": endings.index(rhythm["E"]), "shape_a": shapes["A"], "shape_b": shapes["B"],
            "shape_e": shapes["E"], "centre": centre}
    return notes, info
