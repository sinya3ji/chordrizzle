"""Everything together: piano, bass and, if wanted, drums, at one loudness."""
import random
from dataclasses import dataclass, field

import numpy as np

from . import levels, samples, tone
from .bass import Bass
from .drums import Kit, groove
from .perform import perform, perform_bass

SR = 44100
LUFS = -20.0
BASS_LU, DRUMS_LU = 0.0, -1.0  # loudness next to the piano
FADE = 2.4  # seconds at the very end


@dataclass
class Played:
    """What is played, in seconds and as heard: enough for a MIDI file."""
    seconds: float
    piano: list
    bass: list = field(default_factory=list)
    drums: list = field(default_factory=list)


def play(phrase, drums=False, drum_bars=None):
    piano, seconds = perform(phrase)
    return Played(seconds, piano, perform_bass(phrase) if phrase.get("bass") else [], groove(phrase, drum_bars) if drums else [])


def sound(played, seed=0, treatment="warm", home=None):
    """(n, 2) samples at 44.1 kHz, before the final loudness."""
    from .piano import Piano  # needs pysfizz, which a MIDI file does not
    paths = [samples.piano(home), played.bass and samples.bass(home), played.drums and samples.drums(home)]
    n = int(played.seconds * SR)
    dry = Piano(str(paths[0])).render([x[:4] for x in played.piano], played.seconds)
    out = tone.TREATMENTS[treatment](dry)[:n].astype(float)
    level = levels.loudness(out)
    others = []
    if played.bass:
        others.append((Bass(paths[1]).render(played.bass, played.seconds), BASS_LU))
    if played.drums:
        others.append((Kit(paths[2]).render(played.drums, played.seconds, random.Random(f"drum-takes-{seed}")), DRUMS_LU))
    for x, relative in others:
        out += x * 10 ** ((level + relative - levels.loudness(x)) / 20)
    return tone.finish(out, FADE)
