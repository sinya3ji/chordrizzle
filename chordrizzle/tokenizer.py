"""Notes to tokens and back, without loss (REMI style: bar, position, then the notes).

A sequence is   BOS task instrument key chord*8 | body | EOS
  FULL   body = bar 0 .. bar 7
  CONT   body = PRE bars MID bars            (continue after the given bars)
  FILL   body = PRE bars SUF bars MID bars   (write the missing bars in the middle)

A bar is BAR_n, then for each used position POS_p and its notes: VOICE PITCH DUR VEL.

Room for more instruments: every block below has a fixed start and spare ids, so nothing is
renumbered when an instrument, chord or voice is added. The header names the main instrument
and every bar starts with it; an instrument token appears only where another one takes over.
A phrase for one instrument therefore costs a single instrument token.
"""
PAD, BOS, EOS, FULL, FILL, CONT, PRE, SUF, MID = range(9)  # 9-15 spare
BLOCKS = {  # name: (first id, size)
    "special": (0, 16), "instrument": (16, 16), "voice": (32, 8), "key": (40, 8), "chord": (48, 32),
    "bar": (80, 32), "position": (112, 48), "pitch": (160, 128), "duration": (288, 96), "velocity": (384, 128),
    "spare": (512, 64),
}
VOCAB = 576
STEPS = 48  # grid steps per bar

# The order is part of the format: only ever append.
INSTRUMENTS = ("piano", "bass")  # a note carries the place in this list
VOICES = ("bass", "chord", "echo", "melody")
KEYS = ("C", "Am")
CHORD_NAMES = ("Cmaj9", "C69", "Dm9", "Dm7", "Em7", "Fmaj7", "Fmaj9", "G9sus", "G6", "Am7", "Am9")


class FormatError(ValueError):
    """The tokens do not describe a phrase."""


def tok(block, index):
    first, size = BLOCKS[block]
    if not 0 <= index < size:
        raise ValueError(f"{block} {index} does not fit in the vocabulary")
    return first + index


def kind(token):
    for name, (first, size) in BLOCKS.items():
        if first <= token < first + size:
            return name, token - first
    raise FormatError(f"unknown token {token}")


def header(task, key, chords, instrument=0):
    return [BOS, task, tok("instrument", instrument), tok("key", KEYS.index(key)),
            *(tok("chord", CHORD_NAMES.index(c)) for c in chords)]


def encode_bars(notes, bars=8, main=0):
    """notes: (start, dur, pitch, vel, voice) or (..., voice, instrument). Returns one token list per bar."""
    rows = [[] for _ in range(bars)]
    for n in notes:
        start, dur, pitch, vel, voice = n[:5]
        rows[start // STEPS].append((start % STEPS, n[5] if len(n) > 5 else main, pitch, VOICES.index(voice), dur, vel))
    out = []
    for b, row in enumerate(rows):
        tokens, at, current = [tok("bar", b)], None, main
        # The main instrument comes first at each position.
        for pos, inst, pitch, voice, dur, vel in sorted(row, key=lambda r: (r[0], r[1] != main, *r[1:])):
            if pos != at:
                tokens.append(tok("position", pos))
                at = pos
            if inst != current:
                tokens.append(tok("instrument", inst))
                current = inst
            tokens += [tok("voice", voice), tok("pitch", pitch), tok("duration", dur - 1), tok("velocity", vel)]
        out.append(tokens)
    return out


def join(parts):
    return [t for p in parts for t in p]


def build(task, head, bars, first=0, last=0):
    """Token sequence for one task. Bars first..last-1 are the ones to write (FILL and CONT)."""
    if task == FULL:
        return head + join(bars) + [EOS]
    if task == CONT:
        return head + [PRE] + join(bars[:first]) + [MID] + join(bars[first:]) + [EOS]
    return head + [PRE] + join(bars[:first]) + [SUF] + join(bars[last:]) + [MID] + join(bars[first:last]) + [EOS]


def encode(notes, key, chords, task=FULL, first=0, last=0, main=0):
    return build(task, header(task, key, chords, main), encode_bars(notes, len(chords), main), first, last)


def decode(tokens):
    """Strict reader. Returns {"key", "chords", "notes", "task"}; anything unexpected raises FormatError."""
    tokens = list(tokens)
    if tokens[:1] != [BOS] or EOS not in tokens:
        raise FormatError("no beginning or no end")
    if any(t != PAD for t in tokens[tokens.index(EOS) + 1 :]):
        raise FormatError("tokens after the end")
    tokens = tokens[1 : tokens.index(EOS)]
    if not tokens or tokens[0] not in (FULL, FILL, CONT):
        raise FormatError("no task")
    task, i = tokens[0], 1
    items = [kind(t) for t in tokens] + [("end", 0)]

    def need(name):
        nonlocal i
        if items[i][0] != name:
            raise FormatError(f"{name} expected, found {items[i][0]}")
        i += 1
        return items[i - 1][1]

    main = need("instrument")
    key = need("key")
    chords = []
    while items[i][0] == "chord":
        chords.append(need("chord"))
    if key >= len(KEYS) or not chords or max(chords) >= len(CHORD_NAMES):
        raise FormatError("bad header")
    notes, seen, marks = [], [], []
    while items[i][0] != "end":
        if items[i][0] == "special":
            marks.append((need("special"), len(seen)))
            continue
        bar, at, current = need("bar"), -1, main
        seen.append(bar)
        while items[i][0] == "position":
            pos, previous = need("position"), None
            if pos <= at:
                raise FormatError("positions out of order")
            at = pos
            if items[i][0] not in ("voice", "instrument"):
                raise FormatError("position without notes")
            while items[i][0] in ("voice", "instrument"):
                if items[i][0] == "instrument":
                    current = need("instrument")
                voice, pitch, dur, vel = need("voice"), need("pitch"), need("duration") + 1, need("velocity")
                if voice >= len(VOICES) or vel == 0:
                    raise FormatError("spare token used")
                rank = (current != main, current, pitch, voice)
                if previous is not None and rank <= previous:
                    raise FormatError("notes out of order or doubled")
                previous = rank
                notes.append((bar * STEPS + pos, dur, pitch, vel, VOICES[voice], current))
    n = len(chords)
    names = [m for m, _ in marks]
    cuts = [c for _, c in marks]
    if task == FULL:
        good = not marks and seen == list(range(n))
    elif task == CONT:
        good = names == [PRE, MID] and cuts[0] == 0 and seen == list(range(n))
    else:
        good = names == [PRE, SUF, MID] and cuts[0] == 0
        if good:
            before, after, middle = seen[: cuts[1]], seen[cuts[1] : cuts[2]], seen[cuts[2] :]
            good = before + middle + after == list(range(n))
    if not good:
        raise FormatError("bars missing, doubled or out of order")
    return {"task": task, "key": KEYS[key], "chords": [CHORD_NAMES[c] for c in chords], "main": main, "notes": sorted(notes)}
