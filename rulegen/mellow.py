"""Performer 1, "mellow": held jazz chords, light echoes, a sparse singing top line."""
import random
from dataclasses import asdict, dataclass

from . import theory
from .bass import roots_clear, write_bass
from .melody import FORMS, SPARSE_START, write_melody
from .theory import BAR, CHORDS, FAMILY, PROGRESSIONS

BARS = 8

# Every version stays available, so any earlier round can be rebuilt from its seeds.
RULES = {
    1: {
        "shapes": {"A": ["arch", "rise", "wave", "dip"], "B": ["fall", "arch", "wave", "rise"]},
        "patterns": ["broken", "hold", "late", "push", "rock"],
        "highest_key": 4,
        "forms": FORMS,
        "touch": {"bass": 42, "chord": 37, "melody": 60, "together": 0},  # basic velocities
    },
    # Version 2 changes three things after the first listening round:
    2: {
        # 1. Direction: phrase A goes up and comes back, phrase B climbs, the ending comes home.
        "shapes": {"A": ["arch"], "B": ["rise"]},
        # 2. Accompaniment: chords are held or unfold one by one; no bouncing between bass and chord.
        "patterns": ["broken", "hold"],
        # 3. Register: never transposed upwards.
        "highest_key": 0,
        "forms": FORMS,
        "touch": {"bass": 42, "chord": 37, "melody": 60, "together": 0},
    },
    # Version 3 changes two things after the second listening round:
    3: {
        "shapes": {"A": ["arch"], "B": ["rise"]},
        "patterns": ["broken", "hold"],
        "highest_key": 0,
        # 1. Space: two of the first four bars are left to the chords.
        "forms": SPARSE_START,
        # 2. Balance: chords and bass a little louder, melody a little softer. Chord notes that
        #    start together with a melody note hold back ("together"), so the two never pile up.
        "touch": {"bass": 47, "chord": 47, "melody": 57, "together": -4},
    },
}
# Version 4: the piano of version 3 with a bass player next to it.
RULES[4] = {
    **RULES[3],
    "forms": [(1, ".ABE")],  # the first two bars are always left to the chords
    "bass_line": 60,  # basic velocity; the piano leaves its own low notes out
}
LATEST = 3  # piano alone; version 4 has to be asked for


@dataclass
class Note:
    start: int  # grid steps from the beginning
    dur: int
    pitch: int  # stored in C major / A minor
    vel: int
    voice: str  # bass, chord, echo, melody

    def as_dict(self):
        return asdict(self)


# (start, what, velocity change). what: bass, fifth, all, top (upper two), or a voice index
PATTERNS = {
    "hold": [(0, "bass", 0), (0, "all", 0), (30, "top", -5)],
    "late": [(0, "bass", 0), (12, "all", 0), (30, "top", -5)],
    "push": [(0, "bass", 0), (0, "all", -1), (18, "top", -3), (36, "fifth", -5)],
    "broken": [(0, "bass", 0), (6, 0, -2), (12, 1, -1), (18, 2, 0), (24, 3, 0)],
    "rock": [(0, "bass", 0), (12, "all", 0), (24, "fifth", -5), (36, "top", -5)],
}
BREATH = [(0, "bass", -1), (0, "all", -1), (24, "top", -6)]


def comp_bar(bar, pattern, chord, voicing, bass, melody_onsets, touch):
    base = bar * BAR
    notes = []
    for start, what, dv in pattern:
        at = base + start
        is_echo = start > 0 and what in ("top", "fifth")
        if is_echo and any(abs(at - m) < 6 for m in melody_onsets):
            continue  # leave the space to the melody
        if what == "bass":
            notes.append(Note(at, BAR, bass, touch["bass"] + dv, "bass"))
        elif what == "fifth":
            up = [p for p in (bass + 7, bass - 5) if p % 12 == chord.fifth and theory.BASS_LO <= p < voicing[0] - 2]
            if up:
                notes.append(Note(at, base + BAR - at, up[0], touch["bass"] + dv, "bass"))
        else:
            if what == "all":
                picked = voicing
            elif what == "top":
                picked = voicing[-2:]
            else:
                picked = voicing[what : what + 1] if what < len(voicing) else voicing[-2:-1]
            level = touch["chord"] + dv + (touch["together"] if at in melody_onsets else 0)
            for p in picked:
                lift = 2 if p == voicing[-1] else 0
                notes.append(Note(at, base + BAR - at, p, level + lift, "echo" if is_echo else "chord"))
    return notes


def generate(seed, version=LATEST):
    rules = RULES[version]
    rng = random.Random(f"mellow-{version}-{seed}")
    _, tonic, names = theory.weighted(rng, [(p[0], p) for p in PROGRESSIONS])
    loop = [CHORDS[rng.choice(FAMILY[n])] for n in names]
    shapes = theory.voice_loop(rng, loop)
    basses = theory.bass_loop(rng, loop)
    n = len(loop)
    bars = [(loop[b % n], shapes[b % n], basses[b % n]) for b in range(BARS)]
    has_bass = "bass_line" in rules
    clear = (lambda line: roots_clear(line, bars)) if has_bass else None
    melody, info = write_melody(rng, bars, rules["shapes"], rules["forms"], also=clear)
    onsets = [m[0] for m in melody]
    main = rng.choice(rules["patterns"])
    second = rng.choice([p for p in (main, main, "hold", "late") if p in rules["patterns"]])
    notes = []
    for b, (chord, voicing, bass) in enumerate(bars):
        pattern = PATTERNS[main if b % 4 < 2 else second]
        if b == BARS - 1:
            pattern = BREATH
        notes += comp_bar(b, pattern, chord, voicing, bass, onsets, rules["touch"])
    top = max(m[2] for m in melody)
    low = min(m[2] for m in melody)
    for start, dur, pitch in melody:
        arc = 4 * (pitch - low) / max(1, top - low)  # higher notes a little louder, never sudden
        soft = -2 if dur <= 6 else 0
        notes.append(Note(start, dur, pitch, int(round(rules["touch"]["melody"] + arc + soft)), "melody"))
    # One key can only be struck once at a time: the melody takes it over from the chord.
    taken = {(m[0], m[2]) for m in melody}
    notes = [x for x in notes if x.voice == "melody" or (x.start, x.pitch) not in taken]
    if has_bass:
        notes = [x for x in notes if x.voice != "bass"]
    notes.sort(key=lambda x: (x.start, x.pitch))
    tempo = rng.choice(range(68, 81))
    swing = rng.choice([0.50, 0.53, 0.55, 0.57])
    # Sounding key: keep the melody around the middle of the keyboard and the bass clear.
    keys = [t for t in range(-5, rules["highest_key"] + 1) if top + t <= 74 and low + t >= 57 and theory.BASS_LO + t >= 36 and min(map(min, shapes)) + t >= 46]
    transpose = rng.choice(keys)
    meta = {"performer": "mellow", "version": version, "seed": seed, "tonic": tonic, "chords": [c.name for c in loop],
            "voicings": [list(v) for v in shapes], "bass": list(basses), "pattern": main, "pattern_2": second,
            "tempo": tempo, "swing": swing, "transpose": transpose, **info}
    phrase = {"meta": meta, "notes": notes}
    if has_bass:  # drawn from its own stream: changing the bass rules leaves the piano as it is
        own = random.Random(f"mellow-bass-{version}-{seed}")
        line, more = write_bass(own, bars, loop, [(x.start, x.dur, x.pitch, x.voice) for x in notes], transpose)
        phrase["bass"] = [Note(at, dur, p, rules["bass_line"] + dv + own.choice([-1, 0, 1]), "bass") for at, dur, p, dv in line]
        meta.update(more)
    return phrase
