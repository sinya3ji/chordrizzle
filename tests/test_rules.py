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
from rulegen.limits import bass_problems, problems, stats  # noqa: E402
from rulegen.mellow import RULES, generate  # noqa: E402
from rulegen.theory import CHORDS, SCALE, voicings  # noqa: E402

SEEDS = range(5000, 5300)
# Taken before version 4 was written: score, meta and performance of seeds 5000-5099.
FROZEN = {1: "85ad68d1224b5774", 2: "81f8d2dad238e990", 3: "e94121bdfb5a4440"}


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
                rows = [phrase["meta"], [n.as_dict() for n in phrase["notes"]],
                        [[round(a, 6), round(b, 6), *rest] for a, b, *rest in played], round(total, 6)]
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
            for version in FROZEN:
                self.assertNotIn("bass", generate(seed, version))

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
