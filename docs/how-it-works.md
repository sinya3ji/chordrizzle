# How it works

[繁體中文](how-it-works.zh-TW.md)

chordrizzle has four parts, and each one is a folder:

```
rulegen/      rules  ──►  phrases (notes)  ──►  training data
chordrizzle/  tokenizer + small transformer, trained on those phrases only; command line
render/       notes  ──►  performed notes  ──►  MIDI file and audio (CC0 samples)
evals/        checks on what the model wrote and on audio
```

The model never sees audio. Its only training data are notes written by the rules, and both
rule phrases and model phrases are turned into sound by the same code.

## 1. The rule generator

`rulegen.mellow.generate(seed, version)` writes one eight-bar phrase: a chord loop, a piano
part (held or unfolding chords, light echoes, a sparse top line) and, from version 4 on, a
bass line. Everything follows from the seed, so a phrase is fully described by two numbers.
Version 4 is the default.

A phrase is a dictionary:

- `meta`: chords, key, tempo, swing, transposition, and which rule choices were made;
- `notes`: the piano notes, each with `start` and `dur` in grid steps (48 per bar), `pitch`,
  `vel` (key velocity) and `voice` (`bass`, `chord`, `echo` or `melody`);
- `bass`: the notes of the bass player (versions 4 and later).

What each version does is described in [rules.md](rules.md). `rulegen/refill.py` can write
some bars in the middle of a phrase again while keeping everything around them; the `track`
command uses this for its variations.

## 2. The token format

`chordrizzle/tokenizer.py` turns the notes of a phrase into a list of integers and back
without loss. The layout follows the REMI idea: a bar token, then a position token, then the
notes at that position.

```
BOS task instrument key chord×8 | body | EOS
```

- `task` is one of `FULL`, `FILL`, `CONT` (see [the three tasks](#4-three-training-tasks)).
- `instrument` names the main instrument of the phrase (piano).
- `key` is C or Am; the eight `chord` tokens give the chord of each bar.
- In the body, a bar is `BAR_n`, then for each used position `POS_p` followed by its notes,
  and every note is four tokens: `VOICE PITCH DUR VEL`.
- A bar starts with the main instrument. An instrument token appears only where another
  instrument takes over, so a piano-only phrase pays for a single instrument token, and a
  position where the bass plays costs one more.

Tempo, swing and transposition are **not** in the tokens. The model writes notes on the grid
in C major / A minor; how fast and in which key they are played is decided outside. Since
the bass has a fixed range as heard, a phrase written by the model is afterwards moved to
the nearest key in which every part is in range (`fit_transpose` in `chordrizzle/phrase.py`).

### Vocabulary and room to grow

The vocabulary has 576 ids in fixed blocks. Each block is larger than what is used today, so
adding an instrument, a chord or a voice never renumbers an existing token, and an old
checkpoint keeps reading old data.

| Block | First id | Size | Used now |
|---|---|---|---|
| special (`PAD BOS EOS FULL FILL CONT PRE SUF MID`) | 0 | 16 | 9 |
| instrument | 16 | 16 | piano, bass |
| voice | 32 | 8 | 4 (`bass chord echo melody`) |
| key | 40 | 8 | 2 (`C`, `Am`) |
| chord | 48 | 32 | 11 |
| bar | 80 | 32 | 8 |
| position | 112 | 48 | 48 |
| pitch | 160 | 128 | MIDI 0–127 |
| duration | 288 | 96 | 1–96 steps (up to two bars) |
| velocity | 384 | 128 | 1–127 |
| spare | 512 | 64 | 0 |

The lists of instruments, voices, keys and chords may only ever be appended to; a test checks
that no id has moved.

### A strict reader

`decode()` accepts only sequences that describe a phrase. Positions out of order, a doubled
note, a missing bar, a spare token, or anything after `EOS` raises `FormatError`. When the
model writes something unreadable, it is counted and reported, never silently repaired.

## 3. The model

`chordrizzle/net.py` is a small decoder-only transformer in the style of current language
models, written directly in PyTorch:

| | |
|---|---|
| Layers | 6 |
| Width | 256 |
| Attention heads | 8 |
| Feed-forward | SwiGLU, hidden size 704 |
| Normalisation | RMSNorm before each sub-layer |
| Positions | rotary |
| Biases | none |
| Embeddings | input and output tied |
| Context | 2,048 tokens |
| Parameters | 4,967,680 |

The longest piano-and-bass phrase in the training data is 370 tokens, so the context
leaves room for more instruments. The weights are a 20 MB file.

`Chordrizzle.write()` samples one token at a time until `EOS`, with a temperature and an
optional top-p cut. Nothing constrains the sampling: no rule is enforced while the model
writes, so its mistakes stay visible to the checks.

The command line (`chordrizzle/cli.py`, `writers.py`) is the one place that chooses among
what the model wrote: it lets the model write again, up to ten times, until a phrase breaks
no limit, and says so. The evaluation scripts never do this.

## 4. Three training tasks

Every training example is one phrase, presented in one of three ways
(`chordrizzle/examples.py`):

| Task | Share | Given | To write |
|---|---|---|---|
| `FULL` | 40% | key and chords | all eight bars |
| `FILL` | 40% | key, chords, the bars before and after a gap | one to four missing bars in the middle |
| `CONT` | 20% | key, chords, the first bars | the rest |

```
FULL   header  bar0 … bar7  EOS
CONT   header  PRE bars…  MID bars…  EOS
FILL   header  PRE bars…  SUF bars…  MID bars…  EOS
```

For `FILL` the bars after the gap come *before* the bars to write, so the model can read both
sides before it starts. The header is always given, so it carries no loss. A different task
and a different gap are drawn each time a phrase comes up.

### Keeping training and validation apart

Rules repeat themselves, so a random split would put nearly the same phrase on both sides.
`scripts/make_dataset.py` instead splits by rule choices. Each phrase has a harmony
combination (chords and accompaniment patterns) and a rhythm combination (melody cells and
ending). One in five of each is set aside. Training phrases use no set-aside combination,
validation phrases use only set-aside ones, and phrases that mix the two are left out. A test
set comes from a separate range of seeds and is only used for comparison. Exact repeats are
removed.

## 5. Sound

`render/perform.py` turns grid notes into played notes: swing, a small timing drift in which
neighbouring notes drift together, chords rolled from the bottom, a pedal that lets chord
notes ring until the harmony changes, a slight slowing over the last bar, and one quiet home
chord at the end when the loop does not end at home. The bass and the drums use the piano's
timing, so they stay together.

`render/piano.py` plays the piano part with the sampled piano through
[sfizz](https://sfz.tools/sfizz/), and `render/tone.py` adds one of four tone treatments
(`clear`, `warm`, `felt`, `tape`) with numpy only. `render/bass.py` plays the bass line from
one recording per key. `render/drums.py` is optional: a kick, a snare and a closed hi-hat in
a groove that is made by code and is not part of what the rules or the model write.
`render/mix.py` puts the parts together at fixed loudness relations, and `render/levels.py`
sets the final loudness (−20 LUFS) with plain gain: no compressor and no limiter.
`render/midi.py` writes a standard MIDI file with the same played notes.

The recordings are listed in [CREDITS.md](../CREDITS.md). They are downloaded by scripts and
are not part of the repository.

## Checks

Three kinds of checks, none of which judges taste.

**Notes of a phrase** (`rulegen/limits.py`), after it has been performed:

- piano: no note outside the scale; no melody leap above 7 semitones and not too many leaps;
  melody range neither too wide nor too static; melody inside its register; no note too low;
  no key velocity above 78; no sudden loudness step in the melody; no two notes a semitone
  apart sounding together;
- bass: one note at a time; inside its range; no jump above 10 semitones except an octave;
  inside the scale; every bar starts on the root; not busy, and not busy under a busy melody;
  not the same figure in every bar; ends on a long root; stays below the piano; no semitone
  against the piano;
- melodies of versions 5 and 6: nothing in the opening bars; no overlapping melody notes;
  held notes fit their chord; no key struck by melody and chord at once; no crowding of
  echoes or extra bass notes; a phrase starts early; two to four notes over a bar line;
  nothing below the bass.

**What a model wrote** (`evals/model_check.py`), compared with rule phrases it never saw:

- how many sequences cannot be read, and why;
- how many phrases break a limit, and which one;
- the share of chord notes that fit the chord, and of bars that start on the root;
- copying: the longest run of melody notes that also occurs in a training phrase, and how
  many whole melodies or whole phrases are identical to a training phrase. Rules repeat
  themselves too, so these numbers are always shown next to the same numbers for unseen rule
  phrases.

**Rendered audio** (`evals/audio_check.py`): sample rate, clipping, peak level, silent gaps,
sudden jumps in level, one attack far louder than the others, left–right balance and DC
offset. These catch broken files, not dull music.
