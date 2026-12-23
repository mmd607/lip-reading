"""From a video file to words, topic and measurements."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import face
from .decode import Transcript, transcribe
from .topics import TopicModel, TopicResult

WEIGHTS = face.ROOT / "weights"


@dataclass
class Quality:
    """Can these pixels be lip-read at all? Limits come from results/distance.json: below 12 px the
    general model gets almost every word wrong, and by 24 px it has already lost a lot."""

    mouth_px: float
    turn: float
    face_seen: float

    LOW_PX = 12.0
    GOOD_PX = 30.0

    @property
    def level(self) -> str:
        if self.face_seen < 0.3 or self.mouth_px < self.LOW_PX:
            return "unreadable"
        return "good" if self.mouth_px >= self.GOOD_PX and self.turn < 0.6 and self.face_seen > 0.8 else "weak"


@dataclass
class Segment:
    start: int  # frame numbers at 25 fps
    end: int
    crops: np.ndarray
    transcript: Transcript = field(default_factory=Transcript)


@dataclass
class Analysis:
    track: face.Track
    signals: face.MouthSignals | None
    quality: Quality
    segments: list[Segment]
    topic: TopicResult | None = None

    @property
    def text(self) -> str:
        return " ".join(s.transcript.text for s in self.segments if s.transcript.text)

    @property
    def words(self) -> list[tuple[str, float]]:
        return [w for s in self.segments for w in s.transcript.words]

    @property
    def confidence(self) -> float:
        words = self.words
        return float(np.mean([p for _, p in words])) if words else 0.0


def split_run(start: int, end: int, motion: np.ndarray, longest: int = 300, shortest: int = 50) -> list[tuple[int, int]]:
    """Cut a long stretch at its stillest moments so that no piece exceeds `longest` frames."""
    if end - start <= longest:
        return [(start, end)]
    low, high = start + shortest, min(start + longest, end - shortest)
    # Prefer a late cut among equally still moments.
    cost = motion[low:high] - 1e-6 * np.arange(high - low)
    cut = low + int(np.argmin(cost))
    return [(start, cut), *split_run(cut, end, motion, longest, shortest)]


def locate(video: str | Path, detect: Callable, max_seconds: float | None = None, progress=None) -> Analysis:
    """Everything that needs no lip-reading network: track, measurements, quality and crops."""
    track = face.track_face(face.read_frames(video, max_seconds=max_seconds), detect, progress=progress)
    if not track.seen.any():
        return Analysis(track, None, Quality(0.0, 0.0, 0.0), [])
    points = track.filled()
    signals = face.mouth_signals(points)
    seen = track.seen
    quality = Quality(float(np.median(signals.mouth_px[seen])), float(np.median(signals.turn[seen])), float(seen.mean()))
    pieces = [p for a, b in track.runs() for p in split_run(a, b, signals.motion)]
    if not pieces:
        return Analysis(track, signals, quality, [])
    transforms = np.zeros((len(points), 2, 3))
    for a, b in pieces:
        transforms[a:b] = face.crop_transforms(points[a:b])
    crops = face.crop_mouths(face.read_frames(video, max_seconds=max_seconds), transforms)
    return Analysis(track, signals, quality, [Segment(a, b, crops[a:b]) for a, b in pieces])


class Pipeline:
    """Loads the networks once; `analyse` can then be called for many videos."""

    def __init__(self, device: str | None = None, adapter: str | Path | None = None, topics: TopicModel | None = None):
        import torch

        from .model import load_pretrained
        from .tokenizer import Tokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.detect = face.LandmarkDetector()
        self.tokenizer = Tokenizer()
        self.model = load_pretrained(WEIGHTS / "model.safetensors", self.device, dtype)
        if adapter and Path(adapter).exists():
            from .adapt import load_adapter

            load_adapter(self.model, adapter)
        self.topics = topics or TopicModel()

    def analyse(self, video, beam: int = 20, force: bool = False, max_seconds=None, progress=None) -> Analysis:
        """Set `force` to read lips even when the quality check says it is pointless."""
        result = locate(video, self.detect, max_seconds, progress)
        if result.quality.level == "unreadable" and not force:
            return result
        for segment in result.segments:
            segment.transcript = transcribe(self.model, self.tokenizer, face.to_input(segment.crops), beam)
        result.topic = self.topics.predict(result.words)
        if self.device == "cuda":  # give memory back between videos; other programs share the GPU
            import torch

            torch.cuda.empty_cache()
        return result
