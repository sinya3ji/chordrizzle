"""Download the few CC0 drum recordings the kit uses and verify each of them.

Usage: python scripts/fetch_drums.py [DIR]      (default: local/drums)

The list with checksums is drums.sha256, next to this file. All files come from one fixed commit.
Files that are already there and correct are kept, so an interrupted download can go on.
"""
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from render.samples import HOME, checksum, download  # noqa: E402

URL = "https://raw.githubusercontent.com/sfzinstruments/virtuosity_drums/9f04cf9a734527edfbb0a4eee1f674e45bbf71bc/"
LIST = Path(__file__).with_name("drums.sha256")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HOME / "drums"
    rows = [line.split("  ", 1) for line in LIST.read_text().splitlines()]
    new = 0
    for sha256, name in rows:
        if (out / name).exists() and checksum(out / name) == sha256:
            continue
        download(URL + quote(name), sha256, out / name)
        new += 1
    print(f"{out}: {len(rows)} files, {new} downloaded")


if __name__ == "__main__":
    main()
