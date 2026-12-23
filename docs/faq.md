# Questions and answers

[繁體中文](faq.zh-TW.md)

## About the project

**Was the model trained on existing music?**
No. Every training phrase is written by the rule generator in `rulegen/`, from a seed. No
third-party recording, MIDI file, score or transcription is used as training data or as
material. The training data can be rebuilt exactly with `scripts/make_dataset.py`.

**Did existing music play any part at all?**
Yes, in one way: the design direction was informed by listening to lofi music in general and
by measurements of it — which things to try and which to leave out. None of that music is in
the training data, in the samples or in the repository.

**Then what can the model do that the rules cannot?**
Not much yet, and it is better to say so. A model trained only on rule phrases can at best
write phrases as good as the rules. What it adds today is that it can fill in missing bars
and continue a phrase from any point without a hand-written procedure for it. The longer-term
reason is that a model can later learn from phrases a person has picked, which rules cannot.

**Is this a song generator?**
No. It writes eight-bar phrases of piano and bass as notes. It does not write whole songs
with sections, it does not write lyrics or vocals, and it does not produce audio by itself.

**Does it generate audio?**
The model writes notes only. Audio is made afterwards by playing those notes with recorded
piano and bass samples (all CC0, see [CREDITS.md](../CREDITS.md)). There is no audio model
anywhere in the project.

**Why does everything sound related?**
Because the rules are narrow on purpose: 20 chord loops, two keys before transposition, 68
to 80 beats per minute, one style of accompaniment. Variety comes from the melody and from
the combination of choices, not from different genres.

**What is the weakest part?**
The melody. It follows sensible limits and has a shape, but it is the part that most often
sounds like an exercise rather than a tune. Versions 5 and 6 of the rules are attempts at
this, and neither is a clear improvement.

## Using it

**Do I need a GPU?**
Not for the rule generator, the sound or the tests. For training, see
[training.md](training.md) for the times that were measured. Writing phrases with a trained
model also works on a CPU.

**Which systems are supported?**
It has only been run on Linux with Python 3.12. Nothing in it is Linux-specific on purpose,
but other systems are untested.

**Why are the samples not in the repository?**
They are large, and they are other people's work. The download scripts fetch each set from
its original address and compare the SHA-256 checksum with the one written in the script, so
you get exactly the files the project was built with.

**What are `ffmpeg` and `cmake` needed for?**
`ffmpeg` measures loudness when audio is written. `cmake` is only used to unpack the `.7z`
sample archives (`cmake -E tar`), so no separate 7-Zip program is needed.

**Does the same seed always give the same result?**
For the rules, yes: same seed and same rule version give the same notes, and a test guards
this for every released version. For the model, the same checkpoint, prompt, sampling settings
and seed give the same tokens on the same machine and PyTorch version; across machines this is
not guaranteed.

**What does `--heat-log` do?**
It is optional. If you pass a CSV file that a temperature monitor of your own keeps writing
(columns `ts`, `cpu_pkg`, `cpu_max_core`, `gpu`), training saves and stops with exit code 75
when the machine gets hot or the log goes quiet, and `--resume` continues later. Without the
option nothing is watched.

## The model and the data

**Does the model copy its training phrases?**
`evals/model_check.py` measures this: the longest run of melody notes that also occurs in a
training phrase, and how many whole melodies or phrases are identical to one. Since the rules
repeat themselves too, the same numbers are shown for rule phrases the model never saw, and
the model is judged against those.

**Why is the validation set built so strangely?**
A random split would put almost the same phrase in training and validation, because rule
phrases share chords and rhythm patterns. The split holds back whole combinations of rule
choices instead, so validation asks whether the model can handle combinations it has not
seen. See [how-it-works.md](how-it-works.md#keeping-training-and-validation-apart).

**Why do training seeds start at one million?**
Seed ranges are kept apart by purpose so that nothing used for listening comparisons ends up
in training: training from 1,000,000, the test set from 2,000,000.

**Can I add an instrument, a chord or a voice?**
The token format has spare ids in every block for this. Append to the lists in
`chordrizzle/tokenizer.py`; never reorder or remove, or existing checkpoints and data stop
meaning what they meant. A test checks that no id has moved.

**Can I change a rule?**
Add a new version next to the old ones in `rulegen/mellow.py` instead of editing an old one.
The tests compare each existing version with a stored fingerprint and fail if its output
changes.

## Licence

**What is the licence?**
The code is under the MIT licence (see `LICENSE`). The samples are not part of the repository
and keep their own licence, which is CC0 1.0 for all of them. The terms for generated notes,
for the dataset and for model weights are not decided yet; the README says where that stands.
