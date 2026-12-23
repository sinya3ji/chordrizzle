"""Where the recordings are, and how the scripts/fetch_*.py files get them.

No recording is part of this repository. They go to local/ (ignored by git) or to the folder
named in the environment variable CHORDRIZZLE_SAMPLES.
"""
import hashlib
import os
import subprocess
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("CHORDRIZZLE_SAMPLES") or Path(__file__).resolve().parent.parent / "local")


class MissingSamples(RuntimeError):
    """The recordings have not been downloaded yet."""


def _find(pattern, script, home):
    found = sorted(Path(home or HOME).glob(pattern))
    if not found:
        raise MissingSamples(f"no {pattern.split('/')[0]} recordings in {home or HOME}; get them with: python scripts/{script}")
    return found[0]


def piano(home=None):
    """The SFZ file written by scripts/make_soft_sfz.py."""
    return _find("piano/*/soft_even.sfz", "fetch_piano.py", home)


def bass(home=None):
    """The folder with one recording per key."""
    return _find("bass/*/samples/finger/E.flac", "fetch_bass.py", home).parent


def drums(home=None):
    """The folder with one subfolder per microphone."""
    return _find("drums/Samples/mid", "fetch_drums.py", home).parent


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(url, sha256, path):
    """Fetch one file and keep it only if it is exactly the expected one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, part)
    got = checksum(part)
    if got != sha256:
        part.unlink()
        raise SystemExit(f"checksum mismatch for {url}: {got}")
    part.replace(path)


def fetch_archive(url, sha256, out):
    """Download a .7z file into the empty folder `out` and unpack it there. `cmake -E tar` reads .7z."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    archive = out / "samples.7z"
    download(url, sha256, archive)
    subprocess.run(["cmake", "-E", "tar", "xf", archive.name], cwd=out, check=True)
    archive.unlink()
