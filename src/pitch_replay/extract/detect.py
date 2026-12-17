"""Find people and the ball with RF-DETR, a general detector trained on everyday photos (COCO)."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .device import select_device

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]
COCO_CLASSES = {1: "person", 37: "ball"}
SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


class RFDetrDetector:
    def __init__(
        self,
        size: str = "nano",
        resolution: int = 768,
        device: str = "auto",
        person_conf: float = 0.2,
        ball_conf: float = 0.05,
        weights: Path | None = None,
        batch: int = 8,
    ):
        if size not in SIZES:
            raise ValueError(f"model size must be one of {', '.join(SIZES)}")
        self.size, self.resolution, self.device, self.weights, self.batch = size, resolution, device, weights, batch
        self.person_conf, self.ball_conf = person_conf, ball_conf
        self._model = None

    def _load(self):
        if self._model is None:
            import rfdetr
            import torch

            device = select_device(self.device)
            extra = {} if self.weights is None else {"pretrain_weights": str(Path(self.weights).resolve())}
            model = getattr(rfdetr, SIZES[self.size])(resolution=self.resolution, device=device, **extra)
            # Half precision is 2.6 times faster on an Nvidia card and moves boxes by a third of a pixel.
            self._model = model.inference(batch_size=self.batch, dtype=torch.float16) if device == "cuda" else model
        return self._model

    def detect(self, frames: list[tuple[int, np.ndarray]]) -> pd.DataFrame:
        """Every person and ball in the given (frame number, BGR picture) pairs."""
        rows = []
        for start in range(0, len(frames), self.batch):
            numbers, pictures = zip(*frames[start : start + self.batch])
            pictures = [cv2.cvtColor(picture, cv2.COLOR_BGR2RGB) for picture in pictures]
            # The compiled model only takes full batches.
            pictures += pictures[-1:] * (self.batch - len(pictures))
            found = self._load().predict(pictures, threshold=min(self.person_conf, self.ball_conf))
            for frame, detections in zip(numbers, found):
                for box, confidence, category in zip(detections.xyxy, detections.confidence, detections.class_id):
                    cls = COCO_CLASSES.get(int(category))
                    if cls and confidence >= (self.ball_conf if cls == "ball" else self.person_conf):
                        rows.append((frame, *map(float, box), float(confidence), cls))
        return pd.DataFrame(rows, columns=DET_COLUMNS)
