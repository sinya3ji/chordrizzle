"""Make one listening round of phrases from given seeds.

Usage: python make_round.py --sfz soft_even.sfz --out DIR --seeds S1 S2 ... [--tone-seed S] [--tone warm]

With --tone-seed, one extra phrase is rendered in all tone treatments.

Every seed is used. Nothing is skipped or replaced; a phrase that breaks a limit is
reported, and the fix belongs in the rules.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from render import levels, midi, tone  # noqa: E402
from render.perform import perform  # noqa: E402
from render.piano import Piano  # noqa: E402
from rulegen.limits import problems, stats  # noqa: E402
from rulegen.mellow import LATEST, generate  # noqa: E402


def job(args):
    sfz, out, seed, jobs, lufs, version = args
    phrase = generate(seed, version)
    played, seconds = perform(phrase)
    numbers = stats(phrase, played)
    dry = Piano(sfz).render([n[:4] for n in played], seconds)
    rows = []
    for name, treatment in jobs:
        midi.write_midi(out / f"{name}.mid", played, phrase["meta"]["tempo"])
        wet = tone.finish(tone.TREATMENTS[treatment](dry))
        level, peak = levels.save_at(out / f"{name}.wav", wet, lufs)
        rows.append({"name": name, "treatment": treatment, "seconds": round(seconds, 2), "lufs": level,
                     "true_peak": peak, "problems": problems(numbers), "stats": numbers, "meta": phrase["meta"],
                     "score": [n.as_dict() for n in phrase["notes"]]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sfz", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tone-seed", type=int)
    ap.add_argument("--version", type=int, default=LATEST)
    ap.add_argument("--seeds", required=True, type=int, nargs="+")
    ap.add_argument("--tone", default="warm", choices=list(tone.TREATMENTS))
    ap.add_argument("--lufs", type=float, default=-20.0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.tone_seed is not None:
        jobs.append((a.sfz, a.out, a.tone_seed, [(f"tone_{k}", k) for k in tone.TREATMENTS], a.lufs, a.version))
    jobs += [(a.sfz, a.out, s, [(f"phrase_{i:02d}", a.tone)], a.lufs, a.version) for i, s in enumerate(a.seeds, 1)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for group in pool.map(job, jobs) for r in group]
    (a.out / "round.json").write_text(json.dumps(rows, indent=1))
    bad = [(r["name"], r["problems"]) for r in rows if r["problems"]]
    print(f"{len(rows)} files, {sum(r['seconds'] for r in rows) / 60:.1f} min, limit problems: {bad or 'none'}")


if __name__ == "__main__":
    main()
