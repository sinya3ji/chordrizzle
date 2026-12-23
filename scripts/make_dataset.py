"""Build the training, validation and test phrases from the rules.

Usage: python make_dataset.py --out DIR [--train 10000] [--version 4]

Version 4 is piano and bass, version 3 piano alone.

Only phrases of the form ".ABE" (two bars of chords, then the melody) are kept. A phrase has
two rule combinations: harmony (chords and accompaniment patterns) and rhythm (melody cells and
ending). One in five of each is set aside. Training phrases use neither kind of set-aside
combination, validation phrases use both, and the rest is left out, so the two sets share no
combination. Test phrases come from other seeds and are only compared, never trained on.
Exact repeats are removed. Seeds start at one million; listening rounds use six digits.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chordrizzle.phrase import score  # noqa: E402
from rulegen.bass import INSTRUMENT  # noqa: E402
from rulegen.mellow import LATEST, RULES, generate  # noqa: E402

FORM = ".ABE"
FIRST_SEED, FIRST_TEST_SEED = 1_000_000, 2_000_000


def aside(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 5 == 0


def make(seed, version):
    phrase = generate(seed, version)
    m = phrase["meta"]
    if m["form"] != FORM:
        return None
    harmony = "harmony " + " ".join([*m["chords"], m["pattern"], m["pattern_2"]])
    rhythm = f"rhythm {m['cell_a']} {m['cell_b']} {m['ending']}"
    return {"seed": seed, "harmony": harmony, "rhythm": rhythm, "tempo": m["tempo"], "swing": m["swing"],
            "transpose": m["transpose"], **score(phrase)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--train", type=int, default=10000)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--version", type=int, default=LATEST, choices=RULES)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    want = {"train": a.train, "val": a.val, "test": a.test}
    sets, seen, count = {k: [] for k in want}, set(), Counter()
    with ProcessPoolExecutor(a.workers) as pool:
        for names, first in ((("train", "val"), FIRST_SEED), (("test",), FIRST_TEST_SEED)):
            seed = first
            while any(len(sets[n]) < want[n] for n in names):
                for row in pool.map(partial(make, version=a.version), range(seed, seed + 3000), chunksize=100):
                    count["seeds tried"] += 1
                    if row is None:
                        count["other form"] += 1
                        continue
                    if names == ("test",):
                        name = "test"
                    else:
                        h, r = aside(row["harmony"]), aside(row["rhythm"])
                        name = "val" if h and r else "train" if not h and not r else None
                    if name is None:
                        count["left out by the split"] += 1
                        continue
                    if len(sets[name]) >= want[name]:
                        continue
                    key = json.dumps([row["key"], row["chords"], row["notes"]])
                    if key in seen:
                        count[f"repeats removed ({name})"] += 1
                        continue
                    seen.add(key)
                    sets[name].append(row)
                seed += 3000
    report = {"rules_version": a.version, "form": FORM, "count": dict(count)}
    for name, rows in sets.items():
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (a.out / f"{name}.jsonl").write_text(text)
        tune = lambda r: tuple(tuple(n[:3]) for n in r["notes"] if n[4] == "melody")  # noqa: E731
        report[name] = {"phrases": len(rows), "different melodies": len({tune(r) for r in rows}),
                        "harmony combinations": len({r["harmony"] for r in rows}), "rhythm combinations": len({r["rhythm"] for r in rows}),
                        "notes per phrase": round(sum(len(r["notes"]) for r in rows) / len(rows), 1),
                        "bass notes per phrase": round(sum(len(n) > 5 and n[5] == INSTRUMENT for r in rows for n in r["notes"]) / len(rows), 1),
                        "sha256": hashlib.sha256(text.encode()).hexdigest()}
    for part in ("harmony", "rhythm"):
        both = {r[part] for r in sets["train"]} & {r[part] for r in sets["val"]}
        assert not both, f"train and val share {part} combinations"
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
