"""Several phrases in a row, with parts that come and go: two to three minutes of music.

One theme over one chord loop. It returns at the end, and in between its middle bars are written
again. This is a simple arrangement, not a composition.
"""
from dataclasses import replace

from render.perform import perform
from rulegen.limits import stats
from rulegen.theory import BAR

# (0 for the theme or the number of a variation, bass, drums)
PLAN = [
    (0, False, False),  # the piano alone
    (0, True, True),
    (1, True, True),
    (2, True, False),  # the drums rest
    (3, True, True),
    (0, True, True),
]
LAST_BARS_WITHOUT_DRUMS = 2


def join(parts):
    """parts: [(phrase, with bass)] with one chord loop. Returns one long phrase."""
    move = lambda notes, k: [replace(n, start=n.start + 8 * BAR * k) for n in notes]  # noqa: E731
    first = parts[0][0]
    out = {"meta": {**first["meta"], "bars": 8 * len(parts)},
           "notes": [n for k, (p, _) in enumerate(parts) for n in move(p["notes"], k)]}
    line = [n for k, (p, with_bass) in enumerate(parts) if with_bass for n in move(p.get("bass", []), k)]
    if line:
        out["bass"] = line
        out["meta"]["bass_roots"] = sorted({r for p, _ in parts for r in p["meta"].get("bass_roots", [])})
    return out


def arrange(writer, seed, plan=PLAN, tries=20):
    """Returns (long phrase, bars with drums)."""
    theme = writer.theme(seed)
    phrases, number = {0: theme}, 0
    for wanted in sorted({which for which, _, _ in plan} - {0}):
        for _ in range(tries):
            number += 1
            new = writer.variation(theme, number)
            # It has to follow the theme and lead back to it.
            around = join([(theme, True), (new, True), (theme, True)])
            if new["notes"] != theme["notes"] and not stats(around, perform(around)[0])["rubs"]:
                break
        phrases[wanted] = new
    bars = [8 * k + b for k, (_, _, drums) in enumerate(plan) if drums for b in range(8)]
    whole = join([(phrases[which], with_bass) for which, with_bass, _ in plan])
    return whole, [b for b in bars if b < 8 * len(plan) - LAST_BARS_WITHOUT_DRUMS]
