"""Download the CC0 piano samples and verify them. Usage: python fetch_piano.py <empty-dir>

The samples are not part of this repository. Unpacking uses `cmake -E tar`,
which reads .7z without a separate 7z program.
"""
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = "https://freepats.zenvoid.org/Piano/UprightPianoKW/UprightPianoKW-SFZ+FLAC-20220221.7z"
SHA256 = "3a66da3b25a2fd9499d90bcf09f1aee4431825796e249361b48af59b1201e703"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    archive = out / "piano.7z"
    urllib.request.urlretrieve(URL, archive)
    got = hashlib.sha256(archive.read_bytes()).hexdigest()
    if got != SHA256:
        archive.unlink()
        sys.exit(f"checksum mismatch: {got}")
    subprocess.run(["cmake", "-E", "tar", "xf", archive.name], cwd=out, check=True)
    archive.unlink()
    print(next(out.glob("*/*.sfz")))


if __name__ == "__main__":
    main()
