"""Let a trained model write phrases for the chords of given ones.

Usage: python write.py --model best.pt --like test.jsonl --out FILE.jsonl --task full|fill|cont
                       [--rows 0:500] [--first 3 --last 6] [--temperature 1.0] [--top-p 1.0] [--seed 0] [--heat-log F]

One draw per row. Nothing is repaired, repeated or dropped: the raw tokens are saved, and a
sequence that cannot be read gets an "error" instead of notes. The model does not know in which
key a phrase will sound: "transpose" is moved to the nearest key in which every part is in range,
and "no_key" marks a phrase that has none.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chordrizzle import tokenizer as T  # noqa: E402
from chordrizzle.examples import read  # noqa: E402
from chordrizzle.heat import HeatGuard  # noqa: E402
from chordrizzle.net import load  # noqa: E402
from chordrizzle.phrase import fit_transpose  # noqa: E402

TASKS = {"full": T.FULL, "fill": T.FILL, "cont": T.CONT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--like", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--task", choices=TASKS, default="full")
    ap.add_argument("--rows", default=":")
    ap.add_argument("--first", type=int, default=3)
    ap.add_argument("--last", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--heat-log")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    guard = HeatGuard(a.heat_log) if a.heat_log else None
    if guard and guard.check(force=True):
        return 75
    model, saved = load(a.model, "cuda" if torch.cuda.is_available() else "cpu")
    start, end = (int(x) if x else None for x in a.rows.split(":"))
    rows = read(a.like)[start:end]
    prompts = []
    for r in rows:
        bars, head = T.encode_bars(r["notes"], len(r["chords"])), T.header(TASKS[a.task], r["key"], r["chords"])
        ids = T.build(TASKS[a.task], head, bars, a.first, a.last)
        prompts.append(head if a.task == "full" else ids[: ids.index(T.MID) + 1])
    out = []
    for i in range(0, len(rows), a.batch):
        out += model.write(prompts[i : i + a.batch], a.temperature, a.top_p, seed=a.seed + i, between=guard.check if guard else None)
    bad = moved = stuck = 0
    with a.out.open("w") as f:
        for r, ids in zip(rows, out):
            row = {k: r[k] for k in ("seed", "key", "chords", "tempo", "swing", "transpose")}
            row |= {"task": a.task, "tokens": ids}
            if a.task != "full":
                row |= {"first": a.first, "last": a.last if a.task == "fill" else len(r["chords"])}
            try:
                row["notes"] = T.decode(ids)["notes"]
                key = fit_transpose(row["notes"], r["transpose"])
                if key is None:
                    row["no_key"] = True
                    stuck += 1
                else:
                    moved += key != r["transpose"]
                    row["transpose"] = key
            except T.FormatError as e:
                row["error"] = str(e)
                bad += 1
            f.write(json.dumps(row) + "\n")
    print(json.dumps({"task": a.task, "written": len(rows), "unreadable": bad, "moved to another key": moved, "no key fits": stuck, "temperature": a.temperature, "top_p": a.top_p,
                      "model_step": saved["state"]["step"], "highest": guard.top if guard else None}))


if __name__ == "__main__":
    sys.exit(main())
