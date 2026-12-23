"""Fetch the two pretrained files (about 1 GB) and check them. Resumes after a broken connection.

With a name, only that file:  python scripts/download_weights.py face_landmarker.task
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
FILES = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "model.safetensors": (
        "https://huggingface.co/nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base/resolve/"
        "de73c3a0b4b275103a27f6a5a6b1d12a2a851867/model.safetensors",
        "2fa62ba8750af78d45c5dcddc4eb48bb2187cc12a850903171c45302a8422981",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, path: Path) -> None:
    done = path.stat().st_size if path.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=60) as reply:
        with path.open("ab" if reply.status == 206 else "wb") as out:
            while block := reply.read(1 << 20):
                out.write(block)
                print(f"\r{path.name}: {out.tell() / 1e6:.0f} MB", end="", flush=True)
    print()


if __name__ == "__main__":
    WEIGHTS.mkdir(exist_ok=True)
    for name in sys.argv[1:] or FILES:
        url, sha = FILES[name]
        target, part = WEIGHTS / name, WEIGHTS / f"{name}.part"
        if target.exists() and digest(target) == sha:
            print(f"{name}: already here")
            continue
        for attempt in range(8):
            try:
                fetch(url, part)
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
                print(f"\n{error}; trying again")
                time.sleep(3)
        if not part.exists() or digest(part) != sha:
            part.unlink(missing_ok=True)
            sys.exit(f"{name}: download incomplete or changed, please run again")
        part.replace(target)
