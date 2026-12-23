# Credits and provenance

None of the recordings listed here is stored in this repository. The download scripts in
`scripts/` fetch each item from the address below and refuse to continue if the checksum
differs. The two short audio examples in `examples/` were rendered with these recordings.

Every recording used for sound is published under CC0 1.0. No other recordings, no commercial
sample packs and no output of generative audio models are used anywhere in this project.

## Piano samples

| Item | Value |
|---|---|
| Name | Upright Piano KW, version 2022-02-21, from the FreePats project |
| Page (licence stated there) | https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html |
| File | https://freepats.zenvoid.org/Piano/UprightPianoKW/UprightPianoKW-SFZ+FLAC-20220221.7z |
| Size | 33,294,287 bytes |
| SHA256 | `3a66da3b25a2fd9499d90bcf09f1aee4431825796e249361b48af59b1201e703` |
| Licence | CC0 1.0 (also in `cc0.txt` and `readme.txt` inside the archive) |
| Checked and downloaded | 2026-12-22 |
| Fetched by | `scripts/fetch_piano.py` (which also runs `scripts/make_soft_sfz.py`) |

How it is used: the renderer plays the soft velocity layer only, with per-key tuning and level
corrections measured by `scripts/make_soft_sfz.py`. The samples themselves are not changed.

## Bass samples

| Item | Value |
|---|---|
| Name | Finger Bass YR, version 2019-09-30, from the FreePats project |
| Page (licence stated there) | https://freepats.zenvoid.org/ElectricGuitar/clean-electric-bass.html |
| File | https://github.com/freepats/electric-bass-YR/releases/download/2019-09-30/FingerBassYR-SFZ+FLAC-20190930.7z |
| Size | 3,252,347 bytes |
| SHA256 | `36f87ec9eb086ef25050312522aacf71213c582f46989e0c5a12681304596587` |
| Licence | CC0 1.0 (also in `LICENSE.txt` and `README.txt` inside the archive) |
| Checked and downloaded | 2026-12-23 |
| Fetched by | `scripts/fetch_bass.py` |

How it is used: an electric bass played with fingers, one note at a time. Each key was
recorded once, so a note whose own recording was just used borrows one from up to two
semitones away. Every note is tuned and set to the same loudness, and a tone curve is applied
while it is played. The files themselves are not changed.

## Drum samples (optional)

| Item | Value |
|---|---|
| Name | Virtuosity Drums, from the SFZ Instruments collection |
| Page (licence stated there) | https://github.com/sfzinstruments/virtuosity_drums |
| Version | commit `9f04cf9a734527edfbb0a4eee1f674e45bbf71bc` |
| Files | 48 recordings and the licence text, out of the 620 files of the set: 6,980,763 bytes |
| SHA256 | one per file, in `scripts/drums.sha256` |
| Licence | CC0 1.0 (`LICENSE` in the repository) |
| Checked and downloaded | 2026-12-22 |
| Fetched by | `scripts/fetch_drums.py` |

How it is used: drums are optional. Single hits of kick, snare and closed hi-hat are lowered
in pitch, cut short and darkened while they are played, and the kick is layered with a
higher, shorter copy of itself. The files themselves are not changed.

## Python packages

| Package | Version tested | Licence | Page |
|---|---|---|---|
| pysfizz | 0.1.3 | BSD-2-Clause (bundles sfizz, BSD-2-Clause, and nanobind, BSD-3-Clause) | https://pypi.org/project/pysfizz/ |
| mido | 1.3.3 | MIT | https://pypi.org/project/mido/ |
| numpy | 2.5.5 | BSD-3-Clause and others | https://pypi.org/project/numpy/ |
| soundfile | 0.14.0 | BSD-3-Clause (bundles libsndfile, LGPL-2.1) | https://pypi.org/project/soundfile/ |
| torch (only for training and for writing with a model) | 2.14.0 | BSD-3-Clause | https://pypi.org/project/torch/ |

Installed as their dependencies: cffi 2.1.1, pycparser 3.12, packaging 26.4, typing-extensions 4.16.0.

## Programs

`ffmpeg` measures loudness (EBU R128) and `cmake` unpacks the `.7z` archives. Both are called
as separate programs and are not part of this repository.
