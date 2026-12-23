"""Run with: python -m unittest discover -s tests

The network itself. Skipped where torch is not installed; the rules do not need it.
"""
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import torch
except ImportError:
    raise unittest.SkipTest("needs torch") from None
from chordrizzle import tokenizer as T  # noqa: E402
from chordrizzle.examples import KINDS, Phrases, fixed, kinds  # noqa: E402
from chordrizzle.net import Chordrizzle, Config, load  # noqa: E402
from chordrizzle.phrase import score  # noqa: E402
from rulegen.mellow import generate  # noqa: E402

SMALL = Config(dim=32, layers=2, heads=4, hidden=64, dropout=0.0)


class Network(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.phrases = Phrases([score(generate(seed, 4)) for seed in range(8)])

    def test_looks_only_back(self):
        net = Chordrizzle(SMALL).eval()
        ids = torch.randint(0, T.VOCAB, (2, 40))
        changed = ids.clone()
        changed[:, 25:] = 1
        self.assertTrue(torch.allclose(net(ids)[:, :25], net(changed)[:, :25], atol=1e-5))

    def test_batch_marks_the_bars_to_write(self):
        rng = random.Random(1)
        for task in (T.FULL, T.FILL, T.CONT):
            picks = [self.phrases.example(i, rng, task) for i in range(8)]
            x, y, wanted = self.phrases.batch(picks, 400, "cpu")
            for (ids, begin), row, mark in zip(picks, y, wanted):
                self.assertEqual(int(mark.sum()), len(ids) - begin)
                self.assertEqual(row[mark].tolist(), ids[begin:])
        self.assertEqual(KINDS[kinds("cpu")[T.tok("instrument", 1)]], "instrument")
        self.assertEqual(set(fixed(self.phrases)), {"whole", "fill", "continue"})

    def test_learns(self):
        net = Chordrizzle(SMALL)
        opt = torch.optim.AdamW(net.parameters(), 3e-3)
        x, y, _ = self.phrases.batch([self.phrases.example(i, random.Random(0), T.FULL) for i in range(8)], 400, "cpu")
        seen = []
        for _ in range(30):
            loss = torch.nn.functional.cross_entropy(net(x).flatten(0, 1), y.flatten(), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
            seen.append(loss.item())
        self.assertLess(seen[-1], 0.75 * seen[0])

    def test_saved_and_written(self):
        net = Chordrizzle(SMALL)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.pt"
            torch.save({"config": SMALL.as_dict(), "model": net.state_dict(), "state": {"step": 0}}, path)
            again, _ = load(path)
        prompt = [T.BOS, T.FULL]
        a, b = (n.write([prompt] * 3, seed=5, limit=30) for n in (net, again))
        self.assertEqual(a, b)
        self.assertTrue(all(x[:2] == prompt and len(x) <= 30 for x in a))


if __name__ == "__main__":
    unittest.main()
