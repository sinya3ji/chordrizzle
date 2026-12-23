"""Run with: python -m unittest discover -s tests"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from render.midi import read_midi, write_midi  # noqa: E402
from render.perform import perform, perform_bass  # noqa: E402
from rulegen.limits import bass_problems, melody_problems, problems, stats  # noqa: E402
from rulegen.mellow import RULES, generate  # noqa: E402
from rulegen.theory import CHORDS, SCALE, voicings  # noqa: E402

SEEDS = range(5000, 5300)
# Taken before the next version was written: score, meta and performance of seeds 5000-5099.
FROZEN = {1: "85ad68d1224b5774", 2: "81f8d2dad238e990", 3: "e94121bdfb5a4440", 4: "1c5577426fdf1289",
          5: "b90bc2ed3882cf8d", 6: "00687c2c05bb923f"}


class Rules(unittest.TestCase):
    def test_same_seed_same_notes(self):
        for seed in list(SEEDS)[:20]:
            a, b = generate(seed), generate(seed)
            self.assertEqual(a, b)
            self.assertEqual(perform(a), perform(b))

    def test_old_versions_never_change(self):
        for version, expected in FROZEN.items():
            digest = hashlib.sha256()
            for seed in range(5000, 5100):
                phrase = generate(seed, version)
                played, total = perform(phrase)
                times = lambda notes: [[round(a, 6), round(b, 6), *rest] for a, b, *rest in notes]  # noqa: E731
                rows = [phrase["meta"], [n.as_dict() for n in phrase["notes"]], times(played), round(total, 6)]
                if "bass" in phrase:
                    rows += [[n.as_dict() for n in phrase["bass"]], times(perform_bass(phrase))]
                digest.update(json.dumps(rows, sort_keys=True).encode())
            self.assertEqual(digest.hexdigest()[:16], expected, f"version {version}")

    def test_bass(self):
        """Version 4: one bass note at a time, in range, on the root, away from the piano's notes."""
        for seed in SEEDS:
            phrase = generate(seed, 4)
            self.assertEqual(phrase, generate(seed, 4))
            self.assertEqual(phrase["meta"]["form"], ".ABE")
            self.assertFalse([n for n in phrase["notes"] if n.voice == "bass"])
            piano, bass = perform(phrase)[0], perform_bass(phrase)
            self.assertEqual(bass_problems(phrase, piano, bass), [], f"seed {seed}")
            for version in (1, 2, 3):
                self.assertNotIn("bass", generate(seed, version))

    def test_new_melodies_keep_the_backing(self):
        """Versions 5 and 6: only the melody differs from version 4, and it meets its own limits."""
        written_by_melody = {"version", "melody_tries", "cell_a", "cell_b", "ending", "shape_a", "shape_b", "shape_e", "centre"}
        for seed in SEEDS:
            old = generate(seed, 4)
            lines = [[n for n in old["notes"] if n.voice == "melody"]]
            for version in (5, 6):
                new = generate(seed, version)
                self.assertEqual(new, generate(seed, version))
                self.assertEqual([n for n in new["notes"] if n.voice != "melody"], [n for n in old["notes"] if n.voice != "melody"])
                self.assertEqual(new["bass"], old["bass"])
                self.assertEqual({k: v for k, v in new["meta"].items() if k not in written_by_melody},
                                 {k: v for k, v in old["meta"].items() if k not in written_by_melody})
                piano, bass = perform(new)[0], perform_bass(new)
                self.assertEqual(bass_problems(new, piano, bass), [], f"version {version} seed {seed}")
                self.assertEqual(melody_problems(new, piano, bass), [], f"version {version} seed {seed}")
                lines.append([n for n in new["notes"] if n.voice == "melody"])
            self.assertNotEqual(lines[0], lines[1])
            self.assertNotEqual(lines[1], lines[2])

    def test_melody_limits_catch_mistakes(self):
        """The checks must fail when a good phrase is broken on purpose."""
        def broken(change):
            phrase = generate(5000, 6)
            change([n for n in phrase["notes"] if n.voice == "melody"], phrase)
            return melody_problems(phrase, perform(phrase)[0], perform_bass(phrase))

        def move(k, start):
            return lambda line, phrase: setattr(line[k], "start", start)

        self.assertEqual(broken(lambda line, phrase: None), [])
        self.assertIn("melody in the opening bars", broken(move(0, 84)))
        self.assertIn("melody notes overlap", broken(lambda line, phrase: setattr(line[2], "dur", 96)))
        self.assertIn("melody runs past the end", broken(lambda line, phrase: setattr(line[-1], "dur", 96)))
        self.assertIn("held note does not fit its chord", broken(lambda line, phrase: [setattr(n, "pitch", 66) for n in line]))

        def shorten(line, phrase):
            for n in line:
                n.dur = min(n.dur, 48 - n.start % 48)

        self.assertIn("too few or too many notes over a bar line", broken(shorten))

        def on_a_chord_note(line, phrase):
            chord = next(n for n in phrase["notes"] if n.voice == "chord" and n.start >= 96)
            line[0].start, line[0].pitch = chord.start, chord.pitch

        self.assertIn("melody and piano strike the same key together", broken(on_a_chord_note))

    def test_limits(self):
        for version in RULES:
            for seed in SEEDS:
                phrase = generate(seed, version)
                played, _ = perform(phrase)
                self.assertEqual(problems(stats(phrase, played)), [], f"version {version} seed {seed}")

    def test_chords(self):
        for name, chord in CHORDS.items():
            self.assertTrue(voicings(chord), name)
            self.assertTrue({chord.root, *chord.voicing} | chord.good | chord.stable <= SCALE, name)
            self.assertTrue(chord.stable <= chord.good, name)

    def test_no_overlap_on_one_key(self):
        for seed in SEEDS:
            last = {}
            for start, end, pitch, _, _ in perform(generate(seed))[0]:
                self.assertGreater(end, start)
                self.assertGreaterEqual(start, last.get(pitch, 0), f"seed {seed} pitch {pitch}")
                last[pitch] = end

    def test_midi_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            for seed in list(SEEDS)[:50]:
                phrase = generate(seed)
                played, _ = perform(phrase)
                path = Path(folder) / "x.mid"
                write_midi(path, played, phrase["meta"]["tempo"])
                back = read_midi(path)
                self.assertEqual(sorted((p, v) for *_, p, v in back), sorted((p, v) for _, _, p, v, _ in played))
                for a, b in zip(sorted(back, key=lambda n: (n[2], n[0])), sorted(played, key=lambda n: (n[2], n[0]))):
                    self.assertAlmostEqual(a[0], b[0], delta=0.002)
                    self.assertAlmostEqual(a[1], b[1], delta=0.002)


if __name__ == "__main__":
    unittest.main()
