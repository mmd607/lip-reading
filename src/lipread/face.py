"""Find and follow one face (also a small, far one), measure its mouth, and cut mouth crops.

The landmark model only sees faces that fill a good part of its input. A person at the far
end of a hall does not, so the search runs on overlapping tiles at several scales, and once
a face is found only a magnified window around it is analysed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FPS = 25.0  # the lip-reading network was trained at 25 frames per second
CROP = 96
WINDOW = 384  # side of the magnified face window given to the landmark model

# FaceMesh indices
RIGHT_EYE, LEFT_EYE = [33, 133, 159, 145], [263, 362, 386, 374]
NOSE, CHIN, LIP_TOP, LIP_BOTTOM, LIP_RIGHT, LIP_LEFT = 1, 152, 13, 14, 61, 291


def read_frames(path: str | Path, fps: float = FPS, max_seconds: float | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames resampled to a constant rate using the real timestamps."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("the file has no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        previous, start, n = None, None, 0
        for frame in container.decode(stream):
            t = frame.time if frame.time is not None else n / fps
            start = t if start is None else start
            image = frame.to_ndarray(format="bgr24")
            turn = round((getattr(frame, "rotation", 0) or 0) / 90) % 4  # phone videos
            if turn:
                image = np.ascontiguousarray(np.rot90(image, turn))
            # Emit every output instant that is nearer to the previous frame than to this one.
            while previous is not None and n / fps < (previous[0] + t - start) / 2:
                yield previous[1]
                n += 1
                if max_seconds and n >= max_seconds * fps:
                    return
            previous = (t - start, image)
        if previous is not None and n / fps <= previous[0] + 0.5 / fps:
            yield previous[1]


class LandmarkDetector:
    """MediaPipe FaceLandmarker on a still image: (faces, 478, 2) in pixels."""

    def __init__(self, model: str | Path = ROOT / "weights" / "face_landmarker.task", faces: int = 4):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            # Read as bytes: the native loader cannot open every Windows path.
            base_options=BaseOptions(model_asset_buffer=Path(model).read_bytes()),
            num_faces=faces,
            min_face_detection_confidence=0.4,
        )
        self._net = vision.FaceLandmarker.create_from_options(options)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        image = self._mp.Image(self._mp.ImageFormat.SRGB, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        found = self._net.detect(image).face_landmarks
        if not found:
            return np.zeros((0, 478, 2), np.float32)
        return np.array([[(p.x * w, p.y * h) for p in face[:478]] for face in found], np.float32)


def box_of(points: np.ndarray) -> np.ndarray:
    """(centre x, centre y, side) of a set of landmarks."""
    low, high = points.min(0), points.max(0)
    return np.array([*(low + high) / 2, (high - low).max()], np.float32)


def search(detect: Callable, frame: np.ndarray, zooms=(1, 2, 4)) -> list[np.ndarray]:
    """All faces in a frame, looking closer (smaller tiles) until something is found."""
    h, w = frame.shape[:2]
    for zoom in zooms:
        side = max(min(h, w) / zoom, 96) if zoom > 1 else max(h, w)
        step = side * 0.6
        found: list[np.ndarray] = []
        ys = np.arange(0, max(h - side, 0) + step, step)
        xs = np.arange(0, max(w - side, 0) + step, step)
        for y in np.minimum(ys, max(h - side, 0)).astype(int):
            for x in np.minimum(xs, max(w - side, 0)).astype(int):
                tile = frame[y : y + int(side), x : x + int(side)]
                scale = 640 / max(tile.shape[:2])
                tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                for points in detect(tile):
                    points = points / scale + (x, y)
                    box = box_of(points)
                    if all(np.hypot(*(box[:2] - box_of(f)[:2])) > box[2] / 2 for f in found):
                        found.append(points)
        if found:
            return sorted(found, key=lambda p: -box_of(p)[2])
    return []


def refine(detect: Callable, frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Landmarks of the face near `box`, computed on a magnified window around it."""
    side = max(float(box[2]) * 2.0, 24.0)
    scale = WINDOW / side
    shift = WINDOW / 2 - scale * box[:2]
    matrix = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]], np.float64)
    window = cv2.warpAffine(frame, matrix, (WINDOW, WINDOW), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    found = detect(window)
    if not len(found):
        return None
    centre = np.array([WINDOW / 2, WINDOW / 2])
    best = min(found, key=lambda p: np.hypot(*(box_of(p)[:2] - centre)))
    points = (best - shift) / scale
    # A face half a head away, or of a very different size, is somebody else.
    new = box_of(points)
    if np.hypot(*(new[:2] - box[:2])) > box[2] * 0.6 or not 0.5 < new[2] / box[2] < 2:
        return None
    return points.astype(np.float32)


@dataclass
class Track:
    """Landmarks per 25 fps frame; NaN where the face was not found."""

    points: np.ndarray  # (T, 478, 2)
    size: tuple[int, int]  # frame width, height

    @property
    def seen(self) -> np.ndarray:
        return ~np.isnan(self.points[:, 0, 0])

    def filled(self) -> np.ndarray:
        """Landmarks with gaps linearly interpolated and the ends held."""
        seen = np.flatnonzero(self.seen)
        if not len(seen):
            raise ValueError("no face in this track")
        flat = self.points.reshape(len(self.points), -1)
        t = np.clip(np.arange(len(flat)), seen[0], seen[-1])
        right = np.clip(np.searchsorted(seen, t), 0, len(seen) - 1)
        left = np.where(seen[right] == t, right, np.maximum(right - 1, 0))
        a, b = seen[left], seen[right]
        weight = np.where(b > a, (t - a) / np.maximum(b - a, 1), 0.0)[:, None]
        return (flat[a] * (1 - weight) + flat[b] * weight).reshape(self.points.shape).astype(np.float32)

    def runs(self, max_gap: int = 12, min_len: int = 15) -> list[tuple[int, int]]:
        """Stretches [start, end) where the face is visible, tolerating short gaps."""
        out: list[list[int]] = []
        for i in np.flatnonzero(self.seen):
            if out and i - out[-1][1] <= max_gap:
                out[-1][1] = int(i) + 1
            else:
                out.append([int(i), int(i) + 1])
        return [(a, b) for a, b in out if b - a >= min_len]


def track_face(frames, detect: Callable, retry: int = 12, progress: Callable | None = None) -> Track:
    """Follow the most prominent face. After losing it, search the full frame every `retry` frames."""
    points, box, lost, size = [], None, 0, (0, 0)
    for i, frame in enumerate(frames):
        size = (frame.shape[1], frame.shape[0])
        found = refine(detect, frame, box) if box is not None else None
        if found is None:
            if box is None or lost >= 3:
                if lost % retry == 0 or (box is not None and lost == 3):
                    faces = search(detect, frame)
                    if faces:
                        found = refine(detect, frame, box_of(faces[0]))
                        found = faces[0] if found is None else found
                    box = None
            lost += 1
        if found is not None:
            box, lost = box_of(found), 0
        points.append(found if found is not None else np.full((478, 2), np.nan, np.float32))
        if progress:
            progress(i + 1)
    return Track(np.array(points, np.float32).reshape(-1, 478, 2), size)


@dataclass
class MouthSignals:
    """Per-frame measurements, normalised by the distance between the eyes."""

    opening: np.ndarray
    width: np.ndarray
    jaw: np.ndarray
    turn: np.ndarray  # 0 = facing the camera, about 1 = strongly turned
    mouth_px: np.ndarray  # mouth width in pixels of the original video

    @property
    def motion(self) -> np.ndarray:
        speed = lambda x: np.abs(np.gradient(x)) if len(x) > 1 else np.zeros_like(x)  # noqa: E731
        raw = speed(self.opening) + speed(self.width) + speed(self.jaw)
        return np.convolve(np.pad(raw, 2, "edge"), np.ones(5) / 5, "valid")


def mouth_signals(points: np.ndarray) -> MouthSignals:
    dist = lambda a, b: np.linalg.norm(a - b, axis=-1)  # noqa: E731
    right, left = points[:, RIGHT_EYE].mean(1), points[:, LEFT_EYE].mean(1)
    nose, chin = points[:, NOSE], points[:, CHIN]
    # Head turn squeezes eye distance, so the scale also uses the (turn-proof) eye-chin height.
    scale = np.maximum(dist(right, left), 0.55 * dist((right + left) / 2, chin)) + 1e-6
    mouth = dist(points[:, LIP_RIGHT], points[:, LIP_LEFT])
    a, b = dist(nose, right), dist(nose, left)
    return MouthSignals(
        opening=dist(points[:, LIP_TOP], points[:, LIP_BOTTOM]) / scale,
        width=mouth / scale,
        jaw=dist(nose, chin) / scale,
        turn=np.abs(a - b) / (np.maximum(a, b) + 1e-6) * 1.6,
        mouth_px=mouth,
    )


def _reference() -> np.ndarray:
    face = np.load(ROOT / "assets" / "mean_face.npy")
    return np.stack([face[36:42].mean(0), face[42:48].mean(0), face[31:36].mean(0), face[48:68].mean(0)])


def anchors(points: np.ndarray) -> np.ndarray:
    """(T, 4, 2): right eye, left eye, nose tip, mouth centre."""
    mouth = points[:, [LIP_TOP, LIP_BOTTOM, LIP_RIGHT, LIP_LEFT]].mean(1)
    return np.stack([points[:, RIGHT_EYE].mean(1), points[:, LEFT_EYE].mean(1), points[:, NOSE], mouth], 1)


def crop_transforms(points: np.ndarray, margin: int = 6) -> np.ndarray:
    """(T, 2, 3) similarity transforms that bring each mouth to the centre of a 96x96 crop."""
    marks, reference = anchors(points), _reference()
    out = []
    for i in range(len(marks)):
        m = min(margin, i, len(marks) - 1 - i)
        smooth = marks[i - m : i + m + 1].mean(0)
        smooth = smooth + marks[i].mean(0) - smooth.mean(0)
        matrix = cv2.estimateAffinePartial2D(smooth, reference, method=cv2.LMEDS)[0]
        if matrix is None:  # degenerate landmarks: reuse the last good transform
            matrix = out[-1] if out else np.array([[1.0, 0, 0], [0, 1.0, 0]])
            out.append(matrix)
            continue
        mouth = matrix[:, :2] @ smooth[3] + matrix[:, 2]
        matrix[:, 2] += CROP // 2 - np.round(mouth)
        out.append(matrix)
    return np.array(out)


def crop_mouths(frames, transforms: np.ndarray, start: int = 0) -> np.ndarray:
    """Grey 96x96 mouth crops (uint8) for frames start .. start + len(transforms)."""
    crops = []
    for i, frame in enumerate(frames):
        if i >= start + len(transforms):
            break
        if i >= start:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            crops.append(cv2.warpAffine(grey, transforms[i - start], (CROP, CROP), flags=cv2.INTER_LINEAR))
    return np.array(crops, np.uint8).reshape(-1, CROP, CROP)


def to_input(crops: np.ndarray):
    """uint8 (T, 96, 96) -> normalised float (T, 1, 88, 88)."""
    import torch

    m = (CROP - 88) // 2
    x = torch.from_numpy(np.ascontiguousarray(crops[:, m : m + 88, m : m + 88])).float()
    return ((x / 255.0 - 0.421) / 0.165)[:, None]
