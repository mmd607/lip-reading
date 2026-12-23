"""What distance does to a mouth: fewer pixels, sensor noise, video compression."""

from __future__ import annotations

import cv2
import numpy as np

CROP = 96
MOUTH = 40.0  # typical mouth width, in pixels, inside a normalised 96x96 crop


def shrink(crops: np.ndarray, mouth_px: float, rng: np.random.Generator, noise: float = 2.0, quality=(35, 75)) -> np.ndarray:
    """uint8 (T, 96, 96) -> the same crops as if the mouth had been filmed only `mouth_px` wide.

    The pixel grid lands at a new sub-pixel position in every frame, as it does when a head
    moves. That is what gives several frames together more information than one.
    """
    factor = mouth_px / MOUTH
    if factor >= 1:
        return crops.copy()
    size = max(int(round(CROP * factor)) + 2, 4)
    q = int(rng.integers(*quality))
    offset, drift = rng.uniform(-0.5, 0.5, 2), np.zeros(2)
    out = np.empty_like(crops)
    for i, crop in enumerate(crops):
        drift = 0.9 * drift + rng.normal(0, 0.25, 2)
        shift = offset + drift + 1
        # Area averaging = blur to the new pixel size, then sample.
        sigma = 0.5 / factor
        soft = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), sigma)
        down = np.array([[factor, 0, shift[0]], [0, factor, shift[1]]])
        small = cv2.warpAffine(soft, down, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        small = np.clip(small + rng.normal(0, noise, small.shape), 0, 255).astype(np.uint8)
        small = cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_GRAYSCALE)
        # Back to 96x96 with the (known) alignment, as the face tracker would do it.
        up = cv2.warpAffine(small, down, (CROP, CROP), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        out[i] = up
    return out
