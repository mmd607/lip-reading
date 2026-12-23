"""Cut mouth crops from GRID clips, at the original size and shrunk as if filmed from far away.

    python scripts/prepare_grid.py            # needs data/grid/clips/<speaker>/*.mpg

Speakers have fixed roles: s2, s3 train the adaptation; s4 is for every choice (decoder settings,
best epoch); s5 is only ever used for the reported numbers.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipread import face  # noqa: E402
from lipread.pipeline import locate  # noqa: E402

CLIPS, OUT = ROOT / "data/grid/clips", ROOT / "data/grid/crops"
SIZES = (24, 18, 14, 11, 8)  # mouth widths in pixels
COUNTS = {"s2": 150, "s3": 150, "s4": 40, "s5": 100}
FAR = {"s4": 20, "s5": 50}

_detect = None


def _start():
    global _detect
    cv2.setNumThreads(1)
    _detect = face.LandmarkDetector()


def far_away(frames: list[np.ndarray], factor: float, path: Path, canvas=(1280, 720)) -> None:
    """Shrink the picture, put it in a 720p frame and compress it like a normal camera file."""
    import av

    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=25, options={"crf": "23"})
        stream.width, stream.height, stream.pix_fmt = *canvas, "yuv420p"
        for frame in frames:
            small = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            full = np.full((canvas[1], canvas[0], 3), 96, np.uint8)
            y, x = (canvas[1] - small.shape[0]) // 2, (canvas[0] - small.shape[1]) // 2
            full[y : y + small.shape[0], x : x + small.shape[1]] = small
            noisy = np.clip(full + rng.normal(0, 2, full.shape), 0, 255).astype(np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(noisy, format="bgr24")))
        out.mux(stream.encode())


def job(task):
    clip, sizes = task
    target = OUT / f"{clip.parent.name}_{clip.stem}.npz"
    if target.exists():
        return target.name
    base = locate(clip, _detect)
    if not base.segments:
        return f"no face: {clip}"
    save = {"full": base.segments[0].crops, "full_px": base.quality.mouth_px}
    if sizes:
        frames = list(face.read_frames(clip))
        with tempfile.TemporaryDirectory() as folder:
            for px in sizes:
                video = Path(folder) / f"{px}.mp4"
                far_away(frames, px / base.quality.mouth_px, video)
                found = locate(video, _detect)
                empty = np.zeros((0, 96, 96), np.uint8)
                save[f"px{px}"] = found.segments[0].crops if found.segments else empty
                save[f"px{px}_px"] = found.quality.mouth_px
                save[f"px{px}_seen"] = found.quality.face_seen
    np.savez_compressed(target, **save)
    return target.name


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--workers", type=int, default=8)
    args = args.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for speaker, n in COUNTS.items():
        clips = sorted((CLIPS / speaker).glob("*.mpg"))
        picked = np.random.default_rng(0).permutation(len(clips))[:n]
        tasks += [(clips[j], SIZES if i < FAR.get(speaker, 0) else ()) for i, j in enumerate(picked)]
    with ProcessPoolExecutor(args.workers, initializer=_start) as pool:
        for i, name in enumerate(pool.map(job, tasks), 1):
            if i % 40 == 0 or name.startswith("no face"):
                print(i, len(tasks), name, flush=True)
