"""Run with: python -m unittest discover -s tests"""
import hashlib
import json
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "evals")]
import make_dataset  # noqa: E402
import model_check  # noqa: E402
from chordrizzle import tokenizer as T  # noqa: E402
from chordrizzle.heat import HeatGuard  # noqa: E402
from chordrizzle.check import faults  # noqa: E402
from chordrizzle.phrase import fit_transpose, player, score, to_phrase  # noqa: E402
from render.perform import perform, perform_bass  # noqa: E402
from rulegen.bass import HIGH, INSTRUMENT, LOW  # noqa: E402
from rulegen.limits import problems, stats  # noqa: E402
from rulegen.mellow import generate  # noqa: E402
from rulegen.refill import refill  # noqa: E402
from rulegen.theory import CHORDS  # noqa: E402

SEEDS = range(6000, 7000)


def plain(notes):
    return [tuple(n[:5]) for n in notes]


class Tokens(unittest.TestCase):
    def test_blocks(self):
        end = 0
        for first, size in T.BLOCKS.values():
            self.assertEqual(first, end)
            end += size
        self.assertEqual(end, T.VOCAB)
        self.assertEqual(set(T.CHORD_NAMES), set(CHORDS))

    def test_round_trip(self):
        """1,000 phrases of every rules version come back exactly, for all three tasks."""
        rng = random.Random(1)
        for seed in SEEDS:
            s = score(generate(seed, 1 + seed % 3))
            first = rng.randint(1, 5)
            last = rng.randint(first + 1, 7)
            for task in (T.FULL, T.FILL, T.CONT):
                tokens = T.encode(s["notes"], s["key"], s["chords"], task, first, last)
                back = T.decode(tokens)
                self.assertEqual((back["key"], back["chords"], plain(back["notes"])), (s["key"], s["chords"], s["notes"]))
                self.assertEqual(sum(T.kind(t)[0] == "instrument" for t in tokens), 1)

    def test_same_performance(self):
        for seed in list(SEEDS)[:200]:
            p = generate(seed, 3)
            m, s = p["meta"], score(p)
            again = to_phrase(s, m["tempo"], m["swing"], m["transpose"], m["seed"])
            a, b = perform(p)[0], perform(again)[0]
            self.assertEqual([n for n in a if n[0] < b[-1][0] - 4], [n for n in b if n[0] < b[-1][0] - 4])

    def test_second_instrument(self):
        """An invented second instrument survives the round trip and leaves the piano tokens alone."""
        rng = random.Random(2)
        for seed in list(SEEDS)[:300]:
            s = score(generate(seed, 3))
            other = {(rng.randrange(384), rng.randrange(30, 90)) for _ in range(40)}
            other = [(at, rng.randint(1, 96), pitch, rng.randint(1, 127), rng.choice(T.VOICES), 5) for at, pitch in other]
            mixed = sorted([(*n, 0) for n in s["notes"]] + other)
            tokens = T.encode(mixed, s["key"], s["chords"])
            self.assertEqual(T.decode(tokens)["notes"], mixed)
            piano = [n for n in T.decode(tokens)["notes"] if n[5] == 0]
            alone = T.encode(s["notes"], s["key"], s["chords"])
            self.assertEqual(T.encode(piano, s["key"], s["chords"]), alone)
            for whole, only in zip(T.encode_bars(mixed), T.encode_bars(s["notes"])):  # every piano note keeps its ids
                quads = lambda x: [tuple(x[i : i + 4]) for i, t in enumerate(x) if T.kind(t)[0] == "voice"]  # noqa: E731
                rest = quads(whole)
                for q in quads(only):
                    rest.remove(q)

    def test_piano_and_bass(self):
        """Phrases with a bass line fit the format as it is, and the piano keeps its own tokens."""
        for seed in list(SEEDS)[:300]:
            s = score(generate(seed, 4 + seed % 3))
            self.assertEqual({n[5] for n in s["notes"]}, {0, 1})
            for task in (T.FULL, T.FILL, T.CONT):
                tokens = T.encode(s["notes"], s["key"], s["chords"], task, 2, 5)
                self.assertLess(max(tokens), T.VOCAB)
                self.assertEqual(T.decode(tokens)["notes"], s["notes"])
            piano = [n for n in s["notes"] if n[5] == 0]
            self.assertEqual(T.encode(piano, s["key"], s["chords"]), T.encode(plain(piano), s["key"], s["chords"]))

    def test_bass_survives(self):
        """Tokens, a line of JSON and back: piano and bass are played exactly as before."""
        self.assertEqual(T.INSTRUMENTS[INSTRUMENT], "bass")
        for seed in list(SEEDS)[:300]:
            p = generate(seed, 4 + seed % 3)
            m, s = p["meta"], score(p)
            item = json.loads(json.dumps(T.decode(T.encode(s["notes"], s["key"], s["chords"]))))
            again = to_phrase(item, m["tempo"], m["swing"], m["transpose"], m["seed"])
            self.assertEqual(again["bass"], p["bass"])
            self.assertEqual(perform(again), perform(p))
            self.assertEqual(perform_bass(again), perform_bass(p))
        self.assertNotIn("bass", to_phrase(score(generate(6000, 3)), 70, 0.5, 0, 1))

    def test_key_that_fits(self):
        """A wrong key is moved to one in which the bass can be played, and an impossible phrase is noticed."""
        for seed in list(SEEDS)[:300]:
            p = generate(seed, 4)
            notes, key = score(p)["notes"], p["meta"]["transpose"]
            self.assertEqual(fit_transpose(notes, key), key)
            for wanted in (-5, 0):
                t = fit_transpose(notes, wanted)
                self.assertTrue(all(LOW <= n[2] + t <= HIGH for n in notes if player(n) == INSTRUMENT))
            self.assertIsNone(fit_transpose([(*n[:2], n[2] - 12 * (player(n) == INSTRUMENT and n[0] == 0), *n[3:]) for n in notes]
                                            + [(0, 48, 45, 60, "bass", 1)], key))

    def test_ids_never_move(self):
        """Piano token ids are part of the file format of trained weights."""
        s = score(generate(6000, 3))
        ids = T.encode(s["notes"], s["key"], s["chords"])
        self.assertEqual(hashlib.sha256(repr(ids).encode()).hexdigest()[:16], "a2d29fbb7e97d652")

    def test_bad_sequences(self):
        s = score(generate(6000, 3))
        ids = T.encode(s["notes"], s["key"], s["chords"])
        body = ids.index(T.tok("bar", 0))
        for bad in (ids[:-1], ids[:body] + ids[body + 1 :], ids[:-2] + ids[-1:], ids[:40] + ids[41:], ids[:-1] + [600, T.EOS],
                    ids[:-1] + [T.tok("bar", 7), T.EOS], ids[1:], [T.BOS, T.EOS]):
            with self.assertRaises(T.FormatError):
                T.decode(bad)


class Refill(unittest.TestCase):
    def test_refill(self):
        """Rewriting bars 3-5 keeps every other note and stays within the limits."""
        for seed in range(8000, 8200):
            p = generate(seed, 3)
            again, _ = refill(p, 3, 6, 1)
            notes = again["notes"]
            keep = lambda x: [n for n in x if not 144 <= n.start < 288]  # noqa: E731
            self.assertEqual(sorted(keep(notes), key=repr), sorted(keep(p["notes"]), key=repr))
            self.assertEqual(problems(stats(again, perform(again)[0])), [], f"seed {seed}")


    def test_refill_with_bass(self):
        """The bass is written again under the new melody, and the bars around stay as they were."""
        for seed in range(8000, 8200):
            p = generate(seed, 4)
            again, _ = refill(p, 2, 6, 1)
            for part in ("notes", "bass"):
                keep = lambda x: sorted((n for n in x if not 96 <= n.start < 288), key=repr)  # noqa: E731
                self.assertEqual(keep(again[part]), keep(p[part]))
            self.assertNotEqual(again["notes"], p["notes"])
            self.assertEqual(faults(again), [], f"seed {seed}")
        with self.assertRaises(ValueError):
            refill(generate(8000, 6), 2, 6, 1)


class Evaluation(unittest.TestCase):
    def test_model_check(self):
        """Rule phrases pass, and a missing bass, a broken line and a copied phrase are all counted."""
        rows = [json.loads(json.dumps(make_dataset.make(seed, 4))) for seed in range(7000, 7040)]
        self.assertTrue(all(len(n) == 6 for r in rows for n in r["notes"]))
        self.assertTrue(all(len(n) == 5 for n in make_dataset.make(next(x for x in range(7000, 7040) if make_dataset.make(x, 3)), 3)["notes"]))
        known = model_check.Known(rows[:20])
        out, _ = model_check.describe("rules", rows[20:], known, True)
        self.assertEqual((out["break a limit"], out["unreadable"], out["bars that start on the root"]), (0, 0, 1.0))
        no_bass = {**rows[21], "notes": [n for n in rows[21]["notes"] if n[5] == 0]}
        broken = {k: v for k, v in rows[22].items() if k != "notes"} | {"error": "no task"}
        out, _ = model_check.describe("model", [rows[0], no_bass, broken, {**rows[23], "no_key": True}], known, True)
        self.assertEqual((out["unreadable"], out["same phrase as a training phrase"]), (1, 1))
        self.assertEqual(out["limits"], {"no bass": 1, "no key fits": 1})


class Heat(unittest.TestCase):
    def run_rows(self, rows, step=10):
        """rows: (cpu, gpu) or None when the monitor writes nothing. Returns (index, reason) of the stop."""
        now = [1_700_000_000.0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.csv"
            path.write_text("ts,cpu_pkg,cpu_max_core,ecore_mhz_avg,gpu\n")
            guard = HeatGuard(path, clock=lambda: now[0])
            for i, row in enumerate(rows):
                now[0] += step
                if row:
                    with path.open("a") as f:
                        f.write(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now[0])) + f",{row[0]},{row[0]},3000,{row[1]}\n")
                reason = guard.check()
                if reason:
                    return i, reason
        return None

    def test_guard(self):
        ok = (60.0, 55)
        self.assertIsNone(self.run_rows([ok] * 20))
        self.assertIsNone(self.run_rows([ok, (90.0, 55), ok, (60.0, 82), ok, (84.9, 79)] * 3))  # single peaks
        self.assertEqual(self.run_rows([ok, (85.0, 55), (86.0, 55), ok])[0], 2)
        self.assertEqual(self.run_rows([ok, (60.0, 80), (60.0, 81)])[0], 2)
        self.assertEqual(self.run_rows([ok, (90.0, 55), (60.0, 80)])[0], 2)
        self.assertIsNone(self.run_rows([ok, (90.0, 55)] + [None] * 3))  # one hot line is not counted twice
        self.assertIn("no temperature", self.run_rows([ok] + [None] * 9)[1])
        self.assertIn("no temperature", self.run_rows([None] * 9)[1])
        self.assertIn("no temperature", self.run_rows([ok] + [("", "")] * 9)[1])


if __name__ == "__main__":
    unittest.main()
