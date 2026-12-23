"""Training examples: 40% whole phrases, 40% missing bars in the middle, 20% continuations."""
import random

import torch

from . import tokenizer as T
from .phrase import read  # noqa: F401

KINDS = ("bar", "position", "instrument", "voice", "pitch", "duration", "velocity", "special")


class Phrases:
    def __init__(self, rows):
        self.bars = [T.encode_bars(r["notes"], len(r["chords"])) for r in rows]
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def example(self, i, rng, task=None):
        """(tokens, index where the bars to write begin)"""
        r, n = self.rows[i], len(self.bars[i])
        task = task or rng.choices((T.FULL, T.FILL, T.CONT), (4, 4, 2))[0]
        first = last = 0
        if task == T.FILL:
            size = rng.randint(1, 4)
            first = rng.randint(1, n - 1 - size)
            last = first + size
        elif task == T.CONT:
            first = rng.randint(1, n - 2)
        ids = T.build(task, T.header(task, r["key"], r["chords"]), self.bars[i], first, last)
        return ids, 4 + n if task == T.FULL else ids.index(T.MID) + 1

    def batch(self, picks, width, device):
        """Inputs, targets and a mask that marks the bars to write. The header is a given, so it carries no loss."""
        ids = torch.full((len(picks), width + 1), T.PAD)
        wanted = torch.zeros(len(picks), width + 1, dtype=torch.bool)
        for k, (tokens, begin) in enumerate(picks):
            ids[k, : len(tokens)] = torch.tensor(tokens)
            wanted[k, begin : len(tokens)] = True
        target = ids[:, 1:].clone()
        head = 4 + len(self.bars[0])
        target[:, : head - 1] = -100
        target[target == T.PAD] = -100
        move = lambda x: x.to(device, non_blocking=True)  # noqa: E731
        return move(ids[:, :-1]), move(target), move(wanted[:, 1:])


def fixed(phrases, seed=0):
    """The same questions at every evaluation: each phrase once per task."""
    rng = random.Random(seed)
    return {name: [phrases.example(i, rng, task) for i in range(len(phrases))]
            for name, task in (("whole", T.FULL), ("fill", T.FILL), ("continue", T.CONT))}


def kinds(device):
    """Token id -> index into KINDS."""
    table = torch.full((T.VOCAB,), KINDS.index("special"))
    for k, name in enumerate(KINDS[:-1]):
        first, size = T.BLOCKS[name]
        table[first : first + size] = k
    return table.to(device)
