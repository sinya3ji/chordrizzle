"""Download the CC0 piano recordings, verify them and write the even, soft version of the piano.

Usage: python scripts/fetch_piano.py [EMPTY-DIR]      (default: local/piano, about 33 MB)

The recordings are not part of this repository. Unpacking uses `cmake -E tar`, which reads .7z
without a separate 7z program.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from render.samples import HOME, fetch_archive  # noqa: E402

URL = "https://freepats.zenvoid.org/Piano/UprightPianoKW/UprightPianoKW-SFZ+FLAC-20220221.7z"
SHA256 = "3a66da3b25a2fd9499d90bcf09f1aee4431825796e249361b48af59b1201e703"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME / "piano"
    fetch_archive(URL, SHA256, out)
    from make_soft_sfz import make
    make(next(out.glob("*/*.sfz")))


if __name__ == "__main__":
    main()
