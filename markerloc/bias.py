"""One number against the range bias of the detector.

Corner refinement pulls the corners of a marker inwards by about the same
fraction of a pixel, whatever its size. The marker looks too small and hence too
far away. A side of s pixels that should be s + m makes the range too long by
the factor 1 + m / s.
"""

from dataclasses import replace

import numpy as np

from .detector import FEATURES

SIZE = FEATURES.index("size_px")


def fit_missing_pixels(sizes, ranges, errors):
    """The median of the missing side length (pixels) over training detections."""
    return float(np.median(sizes * errors / (ranges - errors)))


def correct_range(recording, missing):
    """The same run with every measured range corrected."""

    def corrected(d):
        z = d.z.copy()
        z[0] /= 1.0 + missing / d.features[SIZE]
        return replace(d, z=z)

    frames = {s: [corrected(d) for d in frame] for s, frame in recording.frames.items()}
    return replace(recording, frames=frames)
