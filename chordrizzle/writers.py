"""Two ways to get a phrase, with the same two methods: the rules, and a trained model.

theme(seed)              a new phrase of eight bars
variation(theme, number) the same phrase with bars 3 to 6 written again
"""
from rulegen.mellow import LATEST, generate
from rulegen.refill import refill

from . import tokenizer as T
from .check import faults
from .phrase import fit_transpose, score, to_phrase

FIRST, LAST = 2, 6  # the opening chords and the ending stay


class Rules:
    def __init__(self, version=LATEST):
        self.version = version
        self.name = f"rules version {version}"

    def theme(self, seed):
        return generate(seed, self.version)

    def variation(self, theme, number):
        return refill(theme, FIRST, LAST, number)[0]


class Model:
    """The rules choose chords, tempo, swing and key; the model writes every note.

    Nothing the model writes is repaired. If a phrase breaks a limit the model writes another one, up to
    `tries` times; if none is without a fault, the one with the fewest is taken."""

    def __init__(self, path, temperature=1.0, top_p=0.98, tries=10, device="cpu"):
        from .net import load  # needs torch, which the rules do not
        self.net, saved = load(path, device)
        self.settings = {"temperature": temperature, "top_p": top_p}
        self.tries = tries
        self.name = f"model {saved['info']['version']}" if "info" in saved else f"model, step {saved['state']['step']}"
        self.log = []

    def write(self, prompt, seed, frame):
        best = None
        for k in range(self.tries):
            tokens = self.net.write([prompt], seed=seed * 1000 + k, **self.settings)[0]
            phrase, found = self.read(tokens, frame)
            self.log.append("unreadable" if phrase is None else ", ".join(found) or "ok")
            if phrase and not found:
                return phrase
            if phrase and (best is None or len(found) < len(best[1])):
                best = phrase, found
        if best is None:
            raise RuntimeError("the model wrote nothing that can be read; try another seed")
        return best[0]

    @staticmethod
    def read(tokens, frame):
        try:
            item = T.decode(tokens)
        except T.FormatError:
            return None, None
        key = fit_transpose(item["notes"], frame["transpose"])
        phrase = to_phrase(item, frame["tempo"], frame["swing"], frame["transpose"] if key is None else key, frame["seed"])
        return phrase, faults(phrase, with_bass=True) + ["no key fits"] * (key is None)

    def theme(self, seed):
        frame = generate(seed)
        s = score(frame)
        return self.write(T.header(T.FULL, s["key"], s["chords"]), seed, frame["meta"])

    def variation(self, theme, number):
        s = score(theme)
        ids = T.encode(s["notes"], s["key"], s["chords"], T.FILL, FIRST, LAST)
        return self.write(ids[: ids.index(T.MID) + 1], theme["meta"]["seed"] + number, theme["meta"])
