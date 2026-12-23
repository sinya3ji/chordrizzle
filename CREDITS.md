# Credits and provenance

Nothing listed here is stored in this repository. Checked and downloaded on 2026-12-22.

## Piano samples

| Item | Value |
|---|---|
| Name | Upright Piano KW, version 2022-02-21, by the FreePats project |
| Page (licence stated there) | https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html |
| File | https://freepats.zenvoid.org/Piano/UprightPianoKW/UprightPianoKW-SFZ+FLAC-20220221.7z |
| Size | 33,294,287 bytes |
| SHA256 | `3a66da3b25a2fd9499d90bcf09f1aee4431825796e249361b48af59b1201e703` |
| Licence | CC0 1.0 (also in `cc0.txt` and `readme.txt` inside the archive) |

The renderer uses the soft velocity layer only, with per-key tuning and level corrections measured by `scripts/make_soft_sfz.py`.

## Python packages

| Package | Version | Licence | Page |
|---|---|---|---|
| pysfizz | 0.1.3 | BSD-2-Clause (bundles sfizz, BSD-2-Clause, and nanobind, BSD-3-Clause) | https://pypi.org/project/pysfizz/ |
| mido | 1.3.3 | MIT | https://pypi.org/project/mido/ |
| numpy | 2.5.5 | BSD-3-Clause and others | https://pypi.org/project/numpy/ |
| soundfile | 0.14.0 | BSD-3-Clause (bundles libsndfile, LGPL-2.1) | https://pypi.org/project/soundfile/ |

Installed as their dependencies: cffi 2.1.1, pycparser 3.12, packaging 26.4, typing-extensions 4.16.0.
