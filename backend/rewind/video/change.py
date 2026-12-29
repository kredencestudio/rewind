"""Measure how much a fixed camera's picture has changed."""

import av
import cv2
import numpy as np

SIZE = (160, 96)  # width, height
CELL = 16  # pixels, so the picture is judged in 10 x 6 cells


def small_grey(frame: av.VideoFrame) -> np.ndarray:
    """A small, blurred grey copy. The blur removes camera noise, which would look like change."""
    grey = frame.reformat(width=SIZE[0], height=SIZE[1], format="gray").to_ndarray()
    return cv2.GaussianBlur(grey, (5, 5), 0)


def largest_change(a: np.ndarray, b: np.ndarray) -> float:
    """The mean difference in the cell that changed most, from 0 to 255.

    An average over the whole picture would hide a small bag: it covers so few pixels that the
    average barely moves. The worst cell does move.
    """
    diff = cv2.absdiff(a, b).astype(np.float32)
    height, width = diff.shape
    cells = diff.reshape(height // CELL, CELL, width // CELL, CELL).mean(axis=(1, 3))
    return float(cells.max())
