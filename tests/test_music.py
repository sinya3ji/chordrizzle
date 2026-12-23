"""Run with: python -m unittest discover -s tests

Sound, arrangement and the command line. Tests that need the recordings or ffmpeg are skipped
where those are missing; everything else runs on made-up recordings.
"""
import contextlib
import io
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from chordrizzle import cli, tokenizer as T  # noqa: E402
from chordrizzle.check import faults  # noqa: E402
from chordrizzle.phrase import score  # noqa: E402
from chordrizzle.track import arrange  # noqa: E402
from chordrizzle.writers import Model, Rules  # noqa: E402
from render import bass, drums, levels, samples, tone  # noqa: E402
from render.midi import read_midi  # noqa: E402
from render.mix import play  # noqa: E402
from render.perform import perform, perform_bass  # noqa: E402
from rulegen.limits import stats  # noqa: E402
from rulegen.mellow import generate  # noqa: E402

FFMPEG = shutil.which("ffmpeg")


def recordings():
    try:
        return samples.piano() and samples.bass() and samples.drums()
    except samples.MissingSamples:
        return None


def run(*args):
    """What the command prints."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.main([str(x) for x in args])
    return out.getvalue()


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class Sound(Folder):
    def test_bass_is_in_tune(self):
        """Made-up recordings, each out of tune by a different amount: every note comes out right, and on time."""
        t = np.arange(3 * 48000) / 48000
        for i, (name, key) in enumerate(bass.KEYS.items()):
            hz = 440 * 2 ** ((key - 69 + (i % 5 - 2) * 0.12) / 12)
            x = sum(np.sin(2 * np.pi * hz * h * t) / h for h in range(1, 6)) * np.exp(-t) * 0.2
            sf.write(self.folder / f"{name}.flac", np.concatenate([np.zeros(700), x]), 48000)
        notes = [(0.5 + 2 * k, 2.3 + 2 * k, p, 60, "bass") for k, p in enumerate((26, 31, 31, 36, 41))]
        x = bass.Bass(self.folder).render(notes, 11.0)
        self.assertEqual(x.shape, (int(11 * 44100), 2))
        for start, end, pitch, _, _ in notes:
            hz = 440 * 2 ** ((pitch - 69) / 12)
            part = x[int(start * 44100) : int(end * 44100), 0]
            self.assertLess(abs(1200 * np.log2(bass.pitch_of(part, 44100, hz) / hz)), 5)
            before = np.abs(x[int((start - 0.1) * 44100) : int((start - 0.02) * 44100)]).max()
            self.assertLess(before, 0.1 * np.abs(part).max())
        with self.assertRaises(ValueError):
            bass.Bass(self.folder).render([(0.0, 1.0, 50, 60, "bass")], 2.0)

    def test_groove(self):
        for seed in range(5000, 5050):
            phrase = generate(seed)
            hits, closing = drums.groove(phrase), len(perform_bass(phrase)) > len(phrase["bass"])
            self.assertEqual(hits, drums.groove(phrase))
            self.assertEqual({b for _, b, *_ in hits}, set(range(1, 9 if closing else 8)))
            self.assertTrue(all(0 < t < perform(phrase)[1] for *_, t in hits))
            self.assertEqual({b for _, b, *_ in drums.groove(phrase, [2, 3])}, {2, 3})

    def test_drum_list(self):
        """scripts/drums.sha256 names exactly the recordings that the kit can ask for."""
        kit, asked = drums.Kit(self.folder), set()
        hit = np.zeros((48000, 2))
        hit[100:9000] = np.sin(np.arange(8900) * 2 * np.pi * 60 / 48000)[:, None]

        def load(mic, kind, name):
            asked.add(f"Samples/{mic}/{kind}/{mic}_{name}.flac")
            return hit

        kit.load = load
        for layer in (*range(drums.SNARE[0], drums.SNARE[1] + 1), *range(drums.GHOST[0], drums.GHOST[1] + 1)):
            kit.raw_snare(layer)
        for take in (1, 2, 3, 4):
            for layer in (1, 2):
                kit.hit("hat", layer, take)
                kit.raw_kick(layer + 1, take)
        listed = [x.split("  ", 1)[1] for x in (Path(samples.__file__).parent.parent / "scripts/drums.sha256").read_text().splitlines()]
        self.assertEqual(asked, set(listed) - {"LICENSE"})
        self.assertEqual(len(listed), len(set(listed)))

    def test_shorter_drums(self):
        x = np.random.default_rng(1).standard_normal((44100, 2))
        x[:500] = 0
        y = drums.shorten(x, (0.05, 130))
        self.assertTrue(np.array_equal(x[500:2000], y[500:2000]))
        self.assertLess(len(y), 0.65 * 44100)
        self.assertEqual(np.abs(y[-1]).max(), 0)

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_loudness(self):
        x = np.random.default_rng(1).standard_normal((5 * 44100, 2)) * 0.05
        self.assertAlmostEqual(levels.loudness(x * 10) - levels.loudness(x), 20, delta=0.15)
        x[44100] = 3.0  # one sharp peak
        with self.assertRaises(ValueError):
            levels.save_at(self.folder / "a.wav", x, -20)
        level, peak = levels.save_at(self.folder / "a.wav", x, -20, quieter=True)
        self.assertLessEqual(peak, -1.5)
        self.assertLess(level, -20)


class Download(Folder):
    def test_only_the_expected_file_is_kept(self):
        source = self.folder / "source.bin"
        source.write_bytes(b"recording")
        good, to = samples.checksum(source), self.folder / "new/file.bin"
        with self.assertRaises(SystemExit):
            samples.download(source.as_uri(), "0" * 64, to)
        self.assertEqual(list(to.parent.iterdir()), [])
        samples.download(source.as_uri(), good, to)
        self.assertEqual(to.read_bytes(), b"recording")
        with self.assertRaises(SystemExit):  # never unpack over something else
            samples.fetch_archive(source.as_uri(), good, to.parent)


class FakeNet:
    """Stands in for a trained model: returns prepared token sequences."""

    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def write(self, prompts, seed, **settings):
        self.prompts += prompts
        return [self.answers.pop(0) for _ in prompts]


class Writers(unittest.TestCase):
    def model(self, answers, tries=4):
        m = Model.__new__(Model)
        m.net, m.settings, m.tries, m.log = FakeNet(answers), {}, tries, []
        return m

    def tokens(self, seed, version=4, task=T.FULL):
        s = score(generate(seed, version))
        return T.encode(s["notes"], s["key"], s["chords"], task, 2, 6)

    def test_model_takes_the_first_good_one(self):
        good = generate(12)
        m = self.model([self.tokens(11)[:-1], self.tokens(11, 3), self.tokens(12), self.tokens(13)])
        phrase = m.theme(12)
        self.assertEqual((phrase["notes"], phrase["bass"]), (good["notes"], good["bass"]))
        self.assertEqual(m.log, ["unreadable", "no bass", "ok"])
        self.assertEqual(m.net.prompts[0], self.tokens(12)[: len(m.net.prompts[0])])

    def test_model_fills_the_middle(self):
        m = self.model([self.tokens(12, task=T.FILL)])
        theme = generate(12)
        phrase = m.variation(theme, 1)
        self.assertEqual((phrase["notes"], phrase["bass"]), (theme["notes"], theme["bass"]))
        self.assertEqual(m.net.prompts[0][-1], T.MID)

    def test_model_without_a_good_one(self):
        m = self.model([self.tokens(11)[:-1], self.tokens(11, 3), self.tokens(12, 3), self.tokens(13)[:-1]])
        self.assertNotIn("bass", m.theme(12))  # the least bad one, as it was written
        self.assertEqual(len(m.log), 4)

    def test_model_that_writes_nothing(self):
        with self.assertRaises(RuntimeError):
            self.model([self.tokens(11)[:-1]] * 4).theme(12)


class Track(unittest.TestCase):
    def test_track(self):
        for seed in range(1, 13):
            whole, bars = arrange(Rules(), seed)
            self.assertEqual(whole["meta"]["bars"], 48)
            played = play(whole, True, bars)
            self.assertTrue(120 < played.seconds < 180, played.seconds)
            self.assertEqual(stats(whole, played.piano)["rubs"], [], f"seed {seed}")
            self.assertGreaterEqual(min(n.start for n in whole["bass"]), 8 * 48)
            self.assertEqual({b for _, b, *_ in played.drums}, set(bars))
            self.assertFalse(set(bars) & {*range(8), *range(24, 32), 46, 47})
            middle = [sorted((n.start % 384, n.pitch) for n in whole["notes"] if n.start // 384 == k and n.voice == "melody") for k in range(6)]
            self.assertEqual(middle[0], middle[1])
            self.assertEqual(middle[0], middle[5])
            self.assertEqual(len({str(x) for x in middle}), 4)
            self.assertTrue(all(b[0] >= a[1] for a, b in zip(played.bass, played.bass[1:])))


class CommandLine(Folder):
    def setUp(self):
        super().setUp()
        self.nothing = mock.patch.object(samples, "HOME", self.folder / "nothing")

    def test_notes_without_recordings(self):
        with self.nothing:
            for name, more, tracks in (("a", [], (1, 1, 0)), ("b", ["--drums"], (1, 1, 1)), ("c", ["--version", 3], (1, 0, 0))):
                path = self.folder / f"{name}.mid"
                said = run("generate", "--seed", 7, "--out", path, *more)
                self.assertIn(str(path), said)
                self.assertNotIn("limits broken", said)
                self.assertEqual(tuple(int(bool(read_midi(path, c))) for c in (0, 1, 9)), tracks)
            self.assertIn("rules version 4, seed 7", run("track", "--seed", 7, "--out", self.folder / "t.mid"))

    def test_midi_has_the_played_notes(self):
        run("generate", "--seed", 9, "--out", self.folder / "a.mid")
        phrase = generate(9)
        for channel, notes in ((0, perform(phrase)[0]), (1, perform_bass(phrase))):
            got = read_midi(self.folder / "a.mid", channel)
            self.assertEqual(sorted((p, v) for _, _, p, v in got), sorted((n[2], n[3]) for n in notes))
            for a, b in zip(got, sorted(n[:4] for n in notes)):
                self.assertAlmostEqual(a[0], b[0], delta=0.002)

    def test_says_what_is_missing(self):
        with self.nothing, self.assertRaises(SystemExit) as stop:
            run("generate", "--out", self.folder / "a.wav")
        self.assertIn("scripts/fetch_piano.py", str(stop.exception))
        self.assertEqual(list(self.folder.iterdir()), [])
        with self.assertRaises(SystemExit):
            run("generate", "--out", self.folder / "a.mp3")

    @unittest.skipUnless(FFMPEG and recordings(), "needs ffmpeg and the recordings (scripts/fetch_*.py)")
    def test_sound(self):
        run("generate", "--seed", 3, "--drums", "--out", self.folder / "a.wav")
        x, sr = sf.read(self.folder / "a.wav")
        self.assertEqual((sr, x.shape[1]), (44100, 2))
        level, peak = levels.measure(self.folder / "a.wav")
        self.assertAlmostEqual(level, -20, delta=0.3)
        self.assertLess(peak, -1.4)
        self.assertLess(np.abs(x[-100:]).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
