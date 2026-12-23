"""Compare what a model wrote with rule phrases it never saw.

Usage: python model_check.py --train train.jsonl --rules test.jsonl WRITTEN.jsonl [...]

Reports unreadable sequences, broken note limits, and how much is copied from the training
phrases. Rules repeat themselves too, so copying is judged against unseen rule phrases.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chordrizzle.check import faults  # noqa: E402
from chordrizzle.phrase import player, read, to_phrase  # noqa: E402
from rulegen.theory import BAR, CHORDS  # noqa: E402


def tune(r, first=0, last=8):
    return [(n[0], n[1], n[2]) for n in r["notes"] if n[4] == "melody" and first * BAR <= n[0] < last * BAR]


def broken_limits(r, with_bass):
    phrase = to_phrase(r, r["tempo"], r["swing"], r["transpose"], r["seed"])
    return faults(phrase, with_bass) + ["no key fits"] * bool(r.get("no_key"))


def grams(line, n):
    """Runs of n notes: pitches, lengths and the gaps between them, wherever they stand in the bar."""
    for i in range(len(line) - n + 1):
        w = line[i : i + n]
        yield tuple((x[0] - w[0][0], x[1], x[2]) for x in w)


def at(values, share):
    v = sorted(values)
    return v[min(len(v) - 1, int(share * len(v)))]


class Known:
    def __init__(self, rows, longest=16):
        self.runs = [None] + [{g for r in rows for g in grams(tune(r), n)} for n in range(1, longest + 1)]
        self.tunes = {tuple(tune(r)) for r in rows}
        self.whole = {json.dumps([r["chords"], r["notes"]]) for r in rows}

    def longest(self, line):
        best = 0
        for n in range(1, len(self.runs)):
            if not any(g in self.runs[n] for g in grams(line, n)):
                break
            best = n
        return best


def describe(name, rows, known, with_bass, limit=None):
    good = [r for r in rows if "notes" in r]
    broken, silent, chord_ok, chord_all, root_ok, root_all = Counter(), 0, 0, 0, 0, 0
    clean = 0
    for r in good:
        found = broken_limits(r, with_bass)
        silent += found == ["no melody"]
        broken.update(found)
        clean += not found
        for n in r["notes"]:
            start, pitch, voice = n[0], n[2], n[4]
            c = CHORDS[r["chords"][start // BAR]]
            if voice in ("chord", "echo"):
                chord_ok, chord_all = chord_ok + (pitch % 12 in c.voicing), chord_all + 1
            elif voice == "bass" and start % BAR == 0 and player(n) == int(with_bass):
                root_ok, root_all = root_ok + (pitch % 12 == c.root), root_all + 1
    part = [(r.get("first", 0), r.get("last", 8)) for r in good]
    lines = [tune(r, *p) for r, p in zip(good, part)]
    run = [known.longest(x) for x in lines]
    share = [n / max(1, len(x)) for n, x in zip(run, lines)]
    out = {"what": name, "phrases": len(rows), "unreadable": len(rows) - len(good), "reasons": dict(Counter(r["error"] for r in rows if "error" in r)),
           "break a limit": len(good) - clean, "limits": dict(broken), "chord notes that fit": round(chord_ok / max(1, chord_all), 4),
           "bars that start on the root": round(root_ok / max(1, root_all), 4), "melody notes": round(sum(map(len, lines)) / max(1, len(lines)), 2),
           "longest known run": {"median": at(run, 0.5), "p90": at(run, 0.9), "p99": at(run, 0.99), "max": max(run)},
           "same tune as a training phrase": sum(tuple(tune(r)) in known.tunes for r in good),
           "same phrase as a training phrase": sum(json.dumps([r["chords"], r["notes"]]) in known.whole for r in good),
           "forms": dict(Counter("".join("." if not tune(r, 2 * i, 2 * i + 2) else "x" for i in range(4)) for r in good).most_common(4))}
    if limit is not None:
        out["longer run than 99% of rule phrases"] = sum(n > limit for n in run)
        out["mean share of the tune in one known run"] = round(sum(share) / max(1, len(share)), 3)
    return out, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out")
    ap.add_argument("written", nargs="+")
    a = ap.parse_args()
    known, rules = Known(read(a.train)), read(a.rules)
    with_bass = any(player(n) for n in rules[0]["notes"])
    results = []
    for path in a.written:
        rows = read(path)
        span = {k: rows[0][k] for k in ("first", "last") if k in rows[0]}
        base = [{**r, **span} for r in rules]
        _, run = describe("rules", base, known, with_bass)
        limit = at(run, 0.99)
        results.append(describe(f"rules (unseen){' bars ' + str(span) if span else ''}", base, known, with_bass, limit)[0])
        results.append(describe(Path(path).stem, rows, known, with_bass, limit)[0])
    text = json.dumps(results, indent=1)
    if a.out:
        Path(a.out).write_text(text)
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
