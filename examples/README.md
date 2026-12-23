# Examples

Two short pieces with the same chords, tempo and key. In one the rules wrote the notes, in the other the
model did. Both are seed 1, the first one there is; they were not picked from a larger number.

| File | Notes written by | Command |
|---|---|---|
| `rules-seed1.mp3`, `.mid` | the rules, version 4 | `python -m chordrizzle.cli generate --seed 1 --drums --out rules-seed1.wav` |
| `model-seed1.mp3`, `.mid` | the model, chordrizzle v0.1 | `python -m chordrizzle.cli generate --seed 1 --model chordrizzle-v0.1.pt --drums --out model-seed1.wav` |

Each lasts 32 seconds and plays at -20 LUFS. All sounds come from the CC0 recordings listed in `CREDITS.md`.
The `.mp3` files were made from the `.wav` files with `ffmpeg -i NAME.wav -map_metadata -1 -q:a 2 NAME.mp3`.

The rules give the same notes everywhere. The model gives the same notes on the same machine; another
version of torch may round differently and choose other notes.
