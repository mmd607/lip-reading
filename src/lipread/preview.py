"""Small H.264 clip of the mouth crops, as browsers can play it."""

from __future__ import annotations

import io

import cv2
import numpy as np

from .face import FPS


def mouth_video(crops: np.ndarray, size: int = 384) -> bytes:
    import av

    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=int(FPS))
        stream.width = stream.height = size
        stream.pix_fmt = "yuv420p"
        for crop in crops:
            image = cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())
    return buffer.getvalue()
