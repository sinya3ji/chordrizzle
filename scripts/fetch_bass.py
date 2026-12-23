"""Download the CC0 bass recordings and verify them.

Usage: python scripts/fetch_bass.py [EMPTY-DIR]      (default: local/bass, about 3 MB)

The recordings are not part of this repository. Unpacking uses `cmake -E tar`, which reads .7z
without a separate 7z program.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from render.samples import HOME, fetch_archive  # noqa: E402

URL = "https://github.com/freepats/electric-bass-YR/releases/download/2019-09-30/FingerBassYR-SFZ+FLAC-20190930.7z"
SHA256 = "36f87ec9eb086ef25050312522aacf71213c582f46989e0c5a12681304596587"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME / "bass"
    fetch_archive(URL, SHA256, out)
    print(out)


if __name__ == "__main__":
    main()
