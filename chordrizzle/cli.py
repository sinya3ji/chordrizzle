"""Make music from the command line.

  python -m chordrizzle.cli generate --seed 1 --out demo.wav            one phrase, piano and bass
  python -m chordrizzle.cli generate --seed 1 --out demo.wav --drums    with drums
  python -m chordrizzle.cli generate --seed 1 --out demo.mid            notes only, no recordings needed
  python -m chordrizzle.cli generate --seed 1 --model best.pt           notes written by a trained model
  python -m chordrizzle.cli track --seed 1 --out track.wav              two to three minutes

A .wav file always comes with a .mid file of the same name.
"""
import argparse
import sys
from pathlib import Path

from render import samples
from render.midi import write_midi
from render.mix import LUFS, play, sound
from render.tone import TREATMENTS
from rulegen.mellow import LATEST, RULES

from .check import faults
from .writers import Model, Rules


def parser():
    ap = argparse.ArgumentParser(prog="chordrizzle", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name, text, out in (("generate", "one phrase of eight bars, about half a minute", "demo.wav"),
                            ("track", "six phrases with an arrangement, two to three minutes", "track.wav")):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("--seed", type=int, default=1, help="the same seed gives the same music (default 1)")
        p.add_argument("--out", type=Path, default=Path(out), help=f".wav, or .mid for the notes only (default {out})")
        p.add_argument("--model", help="weights written by scripts/train.py; without it the rules write the notes")
        p.add_argument("--temperature", type=float, default=1.0, help="model only: lower is safer (default 1.0)")
        p.add_argument("--device", default="cpu", help="model only: cpu or cuda (default cpu)")
        p.add_argument("--tone", choices=TREATMENTS, default="warm", help="tone of the piano (default warm)")
        if name == "generate":
            p.add_argument("--version", type=int, choices=RULES, default=LATEST, help=f"rules version (default {LATEST})")
            p.add_argument("--drums", action="store_true", help="add drums")
        else:
            p.add_argument("--no-drums", action="store_true", help="leave the drums out")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.out.suffix not in (".wav", ".mid"):
        sys.exit("--out has to end in .wav or .mid")
    track = a.what == "track"
    drums = not a.no_drums if track else a.drums
    if a.out.suffix == ".wav":  # say so before the work, not after it
        try:
            samples.piano(), samples.bass(), drums and samples.drums()
        except samples.MissingSamples as e:
            sys.exit(f"{e}\nWithout recordings, a name ending in .mid still works.")
    writer = Model(a.model, a.temperature, device=a.device) if a.model else Rules(LATEST if track else a.version)
    if track:
        from .track import arrange
        phrase, bars = arrange(writer, a.seed)
    else:
        phrase, bars = writer.theme(a.seed), None
    meta = phrase["meta"]
    played = play(phrase, drums, bars)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_midi(a.out.with_suffix(".mid"), played.piano, meta["tempo"], played.bass, played.drums)
    loop = meta["chords"][:4] if meta["chords"][:4] == meta["chords"][4:] else meta["chords"]
    print(f"{writer.name}, seed {a.seed}: {' '.join(loop)}, {meta['tempo']} bpm, {played.seconds:.0f} s")
    if a.model:
        print(f"phrases written: {len(writer.log)} ({'; '.join(writer.log)})")
    if not track and (found := faults(phrase)):
        print("limits broken:", ", ".join(found))
    print(a.out.with_suffix(".mid"))
    if a.out.suffix == ".wav":
        from render.levels import save_at
        level, peak = save_at(a.out, sound(played, a.seed, a.tone), LUFS, quieter=True)
        print(f"{a.out} ({level:.1f} LUFS, true peak {peak:.1f} dB)")


if __name__ == "__main__":
    main()
