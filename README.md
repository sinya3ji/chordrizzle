# chordrizzle

[繁體中文](README.zh-TW.md)

A small model that writes lofi piano and bass phrases as notes. It is trained from scratch,
and only on phrases written by its own rule generator. The sound comes from CC0 recordings.

**Status: experimental.** This is a learning project with a narrow scope, not a finished
music tool. Please read [what it can and cannot do](#what-it-can-and-cannot-do) first.

## Listen

Two short examples with the same chords, tempo and key, both seed 1 and not picked from a
larger number. Details are in [examples/](examples/README.md).

| Notes written by | Audio | Notes |
|---|---|---|
| the rules (version 4) | [rules-seed1.mp3](examples/rules-seed1.mp3) | [rules-seed1.mid](examples/rules-seed1.mid) |
| the model (chordrizzle v0.1) | [model-seed1.mp3](examples/model-seed1.mp3) | [model-seed1.mid](examples/model-seed1.mid) |

## What this is

- **A rule generator** (`rulegen/`) that writes eight-bar phrases — chords, a piano part and
  a bass line — from a seed. Same seed, same notes.
- **A small transformer** (`chordrizzle/`, about 5 million parameters) trained only on those
  phrases. It can write a phrase for given chords, fill in missing bars, or continue a phrase.
- **A renderer** (`render/`) that performs the notes, plays them with sampled piano, bass and
  optional drums, and writes a MIDI file next to the audio.
- **Checks** (`evals/`, `tests/`) for the notes, for what the model writes, and for the audio.

## Why

Most music models are trained on large collections of other people's music. This project
asks a smaller question: how far do you get when every source is your own or public domain?

- **Trained from scratch.** No pretrained weights are used anywhere.
- **Training data only from our own rules.** No third-party sound, notes or measured values
  are used as training data or as material. The whole dataset can be rebuilt from seeds with
  one script. The design direction was informed by listening to lofi music in general and by
  measurements of it; none of that music is in the data.
- **Sound only from CC0 recordings.** Piano, bass and the optional drums are sample sets
  published under CC0 1.0, downloaded from their original addresses and verified by checksum.
  See [CREDITS.md](CREDITS.md).
- **Small.** The model has 4,967,680 parameters and its weights are a 20 MB file. Training on
  10,000 phrases took 160 seconds on one consumer GPU with about 2.2 GB of its memory.
  Without a GPU it is much slower: expect hours, not minutes.

## What it can and cannot do

It can:

- write an eight-bar phrase of piano and bass in a slow, mellow style, as notes;
- rebuild any rule phrase exactly from its seed and rule version;
- with the trained model: write a phrase for given chords, fill missing bars in the middle of
  a phrase, or continue from the first bars;
- turn the notes into a MIDI file and into audio, with drums if asked;
- string six phrases together into a simple arrangement of about two and a half minutes;
- report how often the model breaks a limit and how much it repeats its training phrases.

It cannot, and does not claim to:

- **It is not a song generator.** One phrase is eight bars, about half a minute. The `track`
  command repeats and varies one phrase with a fixed plan of which instruments play; that is
  a simple arrangement, not a composition.
- **The model is at best as good as the rules.** It has seen nothing else. Where the rules
  are dull, the model is dull in the same way — and unlike the rules it makes mistakes: in
  our test about one phrase in nine written by the model broke at least one of the limits
  that rule phrases always keep.
- **The melody is the weakest part.** It keeps to sensible limits, but it often sounds like
  an exercise rather than a tune. Rule versions 5 and 6 try to address this and are not a
  clear improvement.
- **One style.** Twenty chord loops, 68–80 beats per minute, one kind of accompaniment.
- **No audio generation.** The model writes notes. All sound is recorded samples.
- **The drums are not written by the model or the rules for notes.** They are a fixed kind
  of groove that follows the piano's timing.
- **It does not measure whether the music is good.** The checks catch mistakes.

## Install

Linux with Python 3.12 is the only setup that has been tested. Use it from a clone of the
repository:

```
git clone https://github.com/sinya3ji/chordrizzle.git
cd chordrizzle
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

For training, or for writing with a trained model, PyTorch 2.4 or newer is needed as well:

```
pip install -e ".[train]"
```

Two outside programs are used: `ffmpeg` when a `.wav` file is written (it measures loudness),
and `cmake` to unpack the sample archives. All commands below are run from the repository
folder.

## Download the samples

The recordings are not in this repository. Each script downloads from the original address,
checks the SHA-256 of what arrived, and puts it under `local/`, which git ignores. To keep
the samples somewhere else, set the environment variable `CHORDRIZZLE_SAMPLES` to a folder.

```
python scripts/fetch_piano.py     # 33 MB; also writes the even, soft version of the piano
python scripts/fetch_bass.py      # 3 MB
python scripts/fetch_drums.py     # 7 MB, 49 files; only needed for drums
```

## Make music with one command

```
python -m chordrizzle.cli generate --seed 1 --out demo.wav
```

This writes `demo.wav` (about half a minute of piano and bass at −20 LUFS) and `demo.mid`
with the same notes, and prints the chords and the tempo. Another seed gives another phrase.

| Option | What it does |
|---|---|
| `--drums` | add drums |
| `--out demo.mid` | notes only: needs no samples and no `ffmpeg` |
| `--version 1` … `6` | rule version (default 4); see [docs/rules.md](docs/rules.md) |
| `--tone clear`, `warm`, `felt`, `tape` | tone of the piano (default `warm`) |
| `--model FILE` | let a trained model write the notes |
| `--temperature 1.0` | model only: lower is safer |
| `--device cpu` or `cuda` | model only (default `cpu`) |

A longer piece, about two and a half minutes:

```
python -m chordrizzle.cli track --seed 1 --out track.wav
```

Six phrases of eight bars over one chord loop: the piano alone, then everyone, with the
drums resting for one phrase in the middle. The theme is heard at the beginning and at the
end; in between, its middle bars are written again. `--no-drums` leaves the drums out.

### With the trained model

The weights of chordrizzle v0.1 are meant to be a download on the
[Releases page](https://github.com/sinya3ji/chordrizzle/releases) of the repository, as
`chordrizzle-v0.1.pt` (19,885,281 bytes, SHA-256
`212b9ed9e1526dd66979cc6d53e662efa87c15d3620b08df02703faab8772c7a`). They are not in the git
history.

```
python -m chordrizzle.cli generate --seed 1 --model chordrizzle-v0.1.pt --out demo.wav
```

The rules still choose the chords, tempo, swing and key for the seed; the model writes every
note. Nothing it writes is repaired. If a phrase breaks a limit, the model writes another
one, up to ten times; if none is clean, the one with the fewest faults is used and the
faults are printed.

## Train

Build the data from the rules, train, let the model write, check the result. Each step, with
the output to expect, is described in [docs/training.md](docs/training.md).

```
python scripts/make_dataset.py --out local/data
python scripts/train.py --data local/data --out local/model
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task full --top-p 0.98 --out local/full.jsonl
python evals/model_check.py --train local/data/train.jsonl --rules local/data/test.jsonl local/full.jsonl
```

What we measured for chordrizzle v0.1 (10,000 training phrases of rule version 4; 1,000
phrases written per task, nothing repaired and nothing picked):

| | Whole phrase | Fill the middle | Continue | Rule phrases never seen |
|---|---|---|---|---|
| Cannot be read | 1 | 2 | 1 | 0 |
| Break at least one limit | 11.6% | 13.6% | 10.4% | 0% |
| Identical to a training phrase | 0 | 0 | 0 | 0 |
| Melody identical to a training melody | 0 | 1 | 0 | 3 of 2,000 |

## Tests

```
python -m unittest discover -s tests
```

Tests that need the samples, `ffmpeg` or PyTorch are skipped where those are missing; the
rest run with the Python packages alone.

## Layout

```
rulegen/        the rules: chords, melody, bass, limits
chordrizzle/    tokenizer, model, training examples, command line
render/         performance, sampled instruments, tone, loudness, MIDI
scripts/        download samples, build data, train, write
evals/          checks on model output and on audio
tests/          unit tests
examples/       two short audio examples with their notes
docs/           how it works, training, rule versions, questions
CREDITS.md      every outside source, with address, checksum and licence
```

## Documentation

- [How it works](docs/how-it-works.md): rules, token format, model, training tasks, checks
- [Training](docs/training.md): every step from data to evaluation
- [The rules, version by version](docs/rules.md)
- [Questions and answers](docs/faq.md)

## Sources and licences

| What | Where it comes from | Licence |
|---|---|---|
| Code | this repository | MIT (see `LICENSE`) |
| Piano, bass and drum samples | downloaded by `scripts/fetch_*.py`; not in the repository | CC0 1.0, see [CREDITS.md](CREDITS.md) |
| Python packages | PyPI | listed in [CREDITS.md](CREDITS.md) |
| Training data | written by `rulegen/`, rebuilt by `scripts/make_dataset.py` | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Generated notes, audio examples, model weights | this project | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

The dataset, the notes written by the rules or by the model, the audio examples in `examples/`
and the released model weights are dedicated to the public domain under CC0 1.0: use them for
anything, without asking and without credit.

## Limits

- Eight bars at a time, 4/4 only, 48 steps per bar.
- Two keys (C major and A minor) before transposition, 11 chords, 20 chord loops.
- The model does not know in which key a phrase will sound. For about a third of the whole
  phrases it wrote, the program had to move the phrase to another key to keep the bass in
  range.
- Trained and checked on one machine. The rules give the same notes everywhere; the model
  may choose other notes with another PyTorch version.
- Tested on Linux and Python 3.12 only. The sample downloads were checked against local
  copies of the same files, and the test workflow has not yet run on GitHub.

## Roadmap

Nothing here is promised; it is the order in which things are likely to be tried.

1. A better melody: the part that most needs it.
2. Learning from phrases a person has picked, on top of the rule phrases.
3. More instruments in the token format, which already has room for them.
4. Longer forms than eight bars, written rather than arranged.

## Author

[sinya3ji](https://github.com/sinya3ji)
