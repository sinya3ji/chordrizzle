# Training, step by step

[繁體中文](training.zh-TW.md)

From nothing to a checked model in five steps. All commands are run from the repository
folder, with PyTorch installed (`pip install -e ".[train]"`). No samples are needed: training
works on notes only.

The numbers shown are from the run that produced chordrizzle v0.1. Yours should be close,
and the data should be identical.

| Step | Command | Time we measured |
|---|---|---|
| 1. Build the data | `scripts/make_dataset.py` | about 1 minute, one process |
| 2. Sanity check | `scripts/train.py --overfit 32` | 12 seconds on the GPU |
| 3. Train | `scripts/train.py` | 160 seconds on one consumer GPU |
| 4. Let the model write | `scripts/write.py` | under a minute per 1,000 phrases on the GPU |
| 5. Check what it wrote | `evals/model_check.py` | under a minute |

**Without a GPU** everything still runs, but training is slow: on a single CPU thread one
step took about 8 seconds, and a full run is 3,120 steps. Plan for hours, or train on fewer
phrases. Writing with a trained model is fine on a CPU for a handful of phrases (eight
phrases took under two minutes on one thread).

## 1. Build the data

```
python scripts/make_dataset.py --out local/data
```

This asks the rules for phrases, seed by seed, starting at seed 1,000,000 (training and
validation) and 2,000,000 (test), until it has 10,000 training, 600 validation and 2,000 test
phrases. It writes `train.jsonl`, `val.jsonl`, `test.jsonl` and `report.json`.

- `--version` chooses the rule version. The default, 4, is piano and bass; 3 is piano alone.
- `--train`, `--val`, `--test` set the sizes; `--workers` the number of processes (default 3).

One line of a `.jsonl` file is one phrase: its seed, the rule choices used for the split,
tempo, swing and transposition, and what the model learns — `key`, `chords` and `notes`.
A note is `[start, duration, pitch, velocity, voice, instrument]`, with instrument 0 for the
piano and 1 for the bass.

Expected in `report.json` for the defaults:

```
"rules_version": 4, "form": ".ABE"
"count": {"seeds tried": 21000, "left out by the split": 5505}
"train": {"phrases": 10000, "different melodies": 9996, "harmony combinations": 324,
          "rhythm combinations": 779, "notes per phrase": 61.4, "bass notes per phrase": 11.0,
          "sha256": "a498839f714892d04e1caaf6d700473ca5bdfd696eb39f76649dd9f52843cba3"}
"val":   {"phrases": 600,  ... "sha256": "c4ca482002df97570854f267bde6349668cf21e94ba7575d0fc14505e2c2d046"}
"test":  {"phrases": 2000, ... "sha256": "cda9ea40248066bcf6a54022c27ce4da4eb14e3a4bcf5d3cf07059f9ec991ef6"}
```

The rules are deterministic, so the three checksums should match exactly. If they do not,
your data differs from ours and the numbers below will too.

How the split keeps training and validation apart is explained in
[how-it-works.md](how-it-works.md#keeping-training-and-validation-apart). The script stops
with an error if the two sets share a harmony or rhythm combination.

## 2. Sanity check: learn a few phrases by heart

```
python scripts/train.py --data local/data --out local/overfit --overfit 32 --epochs 400
```

With `--overfit N` the model sees only the first N training phrases, one batch per step,
with dropout and weight decay switched off. A model and a training loop that work can
memorise 32 phrases, so the training loss should fall from about 6.36 (the logarithm of the
vocabulary size, which is what guessing costs) to almost nothing: we saw 1.76 after 100 steps
and 0.009 after 400. If it does not fall, something is broken and the full run is not
worth starting.

## 3. Train

```
python scripts/train.py --data local/data --out local/model
```

Defaults: 20 epochs, batch 64, AdamW with learning rate 0.001, 150 warm-up steps and a cosine
decay, weight decay 0.1, dropout 0.1, gradient clipping at 1.0. On a GPU it uses bfloat16
autocast.

Every line that is printed is also written to `local/model/log.jsonl`:

```
{"parameters": 4967680, "phrases": 10000, "width": 384, "longest": 370, "steps": 3120, "per_epoch": 156, ...}
{"step": 0, "val": {"whole": 6.34, "fill": 6.35, "continue": 6.38, ...}}
{"step": 100, "train": ..., "norm": ..., "lr": ..., "s": ...}
...
{"step": 1872, "epoch": 12, "val": {"whole": 0.148, "fill": 0.141, "continue": 0.135, "kinds": {...}, "all": 0.143}, "best": true}
...
{"finished": true, "stopped": null, "step": 3120, "seconds": 160.2, ..., "gpu_memory_mib": 2228}
```

- `val` is the mean loss per token on the bars the model has to write, for each of the three
  tasks, on the same validation questions every time. `all` weighs them 40/40/20 like the
  training mix. `kinds` splits the loss by kind of token; pitch is the hardest.
- `best.pt` is saved whenever `all` improves; `last.pt` every five epochs and at the end.
- In our run the best epoch was 12 (`all` = 0.143). After that the validation loss did not
  improve any more, so more epochs alone do not help; `best.pt` is the one to use.

Options worth knowing:

- `--resume` continues from `last.pt` in the same folder.
- `--threads` sets the number of CPU threads PyTorch may use (default 3).
- `--heat-log FILE` is optional and for machines that run hot. `FILE` is a CSV that a
  temperature monitor of your own keeps writing, with the columns `ts`, `cpu_pkg`,
  `cpu_max_core` and `gpu`. When two readings in a row are at or above 85 °C for the CPU or
  80 °C for the GPU, or the file has had no new reading for a minute, training saves and
  stops with exit code 75. Start it again with `--resume`.

## 4. Let the model write

```
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task full --top-p 0.98 --out local/full.jsonl
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task fill --top-p 0.98 --out local/fill.jsonl
python scripts/write.py --model local/model/best.pt --like local/data/test.jsonl --rows 0:1000 --task cont --top-p 0.98 --out local/cont.jsonl
```

For every chosen row of the test file the model gets that phrase's key and chords and writes
once:

- `--task full`: all eight bars;
- `--task fill`: bars `--first` to `--last` − 1 (default 3 to 5, counted from 0), with the
  bars around them given;
- `--task cont`: everything from bar `--first` on.

One draw per row. Nothing is repaired, repeated or dropped. The raw tokens are saved, and a
sequence that cannot be read gets an `"error"` instead of notes. Because the model does not
know in which key a phrase will sound, `transpose` is moved to the nearest key in which every
part is in range, and `no_key` marks a phrase that has none.

The script prints one summary line. Ours for `--task full`:

```
{"task": "full", "written": 1000, "unreadable": 1, "moved to another key": 316, "no key fits": 2, ...}
```

## 5. Check what it wrote

```
python evals/model_check.py --train local/data/train.jsonl --rules local/data/test.jsonl local/full.jsonl local/fill.jsonl local/cont.jsonl
```

For each written file two lines are printed: first the same measurements for the 2,000 rule
phrases of the test set, which the model never saw, and then for the model. Rules repeat
themselves, so the model is judged against that first line, not against zero. `--out FILE`
also saves everything as JSON.

Our results, 1,000 phrases per task:

| | Whole phrase | Fill the middle | Continue | Rules, never seen |
|---|---|---|---|---|
| Cannot be read | 1 | 2 | 1 | 0 |
| Break at least one limit | 116 (11.6%) | 136 (13.6%) | 104 (10.4%) | 0 |
| Chord notes that fit the chord | 100% | 100% | 100% | 100% |
| Bars that start on the root | 100% | 100% | 100% | 100% |
| Identical to a training phrase | 0 | 0 | 0 | 0 |
| Melody identical to a training melody | 0 | 1 | 0 | 3 of 2,000 |
| Longest run of melody notes also found in training, median | 6 | 5 | 5 | 6 / 5 / 5 |

The limits broken most often were a melody that is too static, too many leaps, and a bass
line that is too busy or the same in every bar. The limits are listed in
[how-it-works.md](how-it-works.md#checks).

What this says, and what it does not: the model has learned the format and the harmony
almost perfectly and does not copy its training phrases more than the rules repeat
themselves. It breaks a limit about once in nine phrases, where the rules never do. None of
this says whether a phrase is pleasant to hear.

## Listening to the result

```
python -m chordrizzle.cli generate --seed 1 --model local/model/best.pt --out demo.wav
```

This needs the samples (see the README). When the model writes for the command line, a phrase
that breaks a limit is written again, up to ten times, and the faults are printed if none is
clean. `evals/audio_check.py demo.wav` looks for broken audio: clipping, gaps, sudden jumps.

## Publishing weights

The file to share is `best.pt` with the optimiser state left out, about 20 MB. Git ignores
`*.pt`; weights belong on the Releases page of the repository, with their SHA-256 next to
them, not in the git history.
