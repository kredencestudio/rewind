"""Find people, bags and vehicles with YOLOv8 and follow them between frames with ByteTrack."""

from dataclasses import dataclass

import numpy as np
import torch
from ultralytics import YOLO

PERSON = "person"
BAGS = {"backpack", "handbag", "suitcase"}
VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck"}


@dataclass(frozen=True)
class Detection:
    # None until ByteTrack is sure enough to follow it.
    track: int | None
    label: str
    confidence: float
    # x1, y1, x2, y2 from 0 to 1.
    box: tuple[float, float, float, float]


class Tracker:
    def __init__(self, weights: str):
        self._yolo = YOLO(weights)
        self._device = 0 if torch.cuda.is_available() else "cpu"
        wanted = {PERSON} | BAGS | VEHICLES
        self._classes = [i for i, name in self._yolo.names.items() if name in wanted]
        self._fresh = True

    def reset(self) -> None:
        """Forget all tracks. Call before each video, or numbers carry over from the last one."""
        self._fresh = True

    def update(self, bgr: np.ndarray) -> list[Detection]:
        # A low threshold on purpose: ByteTrack uses weak boxes to keep a track alive while someone
        # is partly hidden, but starts new tracks only from strong ones.
        result = self._yolo.track(
            bgr,
            persist=not self._fresh,
            tracker="bytetrack.yaml",
            classes=self._classes,
            conf=0.1,
            device=self._device,
            verbose=False,
        )[0]
        self._fresh = False
        boxes = result.boxes
        tracks = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [
            Detection(track, result.names[int(cls)], conf, tuple(box))
            for track, cls, conf, box in zip(
                tracks, boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True
            )
        ]
