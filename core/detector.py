"""YOLO26n + ByteTrack detector wrapper and 640x640 letterbox preprocessing."""

from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import config


def letterbox_square(
    frame: np.ndarray,
    target_size: int = config.TARGET_SIZE,
    color: tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """Resize and letterbox-pad a frame to (target_size, target_size, 3) without stretching."""
    h, w = frame.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w = round(w * scale)
    new_h = round(h * scale)

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )


def load_yolo_model(model_path: Path = config.MODEL_PATH) -> YOLO:
    """Load YOLO26n onto CUDA device 0 (raises if CUDA is unavailable)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. GPU inference on device=0 is required.")

    source = str(model_path) if model_path.exists() else "yolo26n.pt"
    model = YOLO(source)
    model.to("cuda:0")
    return model


def track_persons(
    model: YOLO,
    frame: np.ndarray,
    conf: float = config.DEFAULT_CONF_THRESHOLD,
    imgsz: int = config.TARGET_SIZE,
    tracker: str = "bytetrack.yaml",
) -> list[dict]:
    """Run Ultralytics tracker on a 640x640 frame and return filtered person track dicts."""
    results = model.track(
        frame,
        tracker=tracker,
        persist=True,
        classes=[0],
        conf=conf,
        imgsz=imgsz,
        device=0,
        verbose=False,
    )

    boxes = results[0].boxes
    if boxes is None or boxes.id is None:
        return []

    xyxy_list = boxes.xyxy.int().tolist()
    track_ids = boxes.id.int().tolist()
    confidences = boxes.conf.tolist()

    detections: list[dict] = []
    for (x1, y1, x2, y2), track_id, score in zip(xyxy_list, track_ids, confidences):
        if (x2 - x1) * (y2 - y1) < config.MIN_BOX_AREA:
            continue
        detections.append(
            {
                "track_id": track_id,
                "bbox": (x1, y1, x2, y2),
                "conf": score,
                "anchor": ((x1 + x2) // 2, y2),
            }
        )

    return detections


def detect_persons(
    model: YOLO,
    frame: np.ndarray,
    conf: float = config.DEFAULT_CONF_THRESHOLD,
    imgsz: int = config.TARGET_SIZE,
) -> list[dict]:
    """Run single-frame person detection (used for uploaded photos)."""
    results = model.predict(
        source=frame,
        classes=[0],
        conf=conf,
        imgsz=imgsz,
        device=0,
        verbose=False,
    )

    boxes = results[0].boxes
    if boxes is None:
        return []

    xyxy_list = boxes.xyxy.int().tolist()
    confidences = boxes.conf.tolist()

    detections: list[dict] = []
    for idx, ((x1, y1, x2, y2), score) in enumerate(zip(xyxy_list, confidences), start=1):
        if (x2 - x1) * (y2 - y1) < config.MIN_BOX_AREA:
            continue
        detections.append(
            {
                "track_id": idx,
                "bbox": (x1, y1, x2, y2),
                "conf": score,
                "anchor": ((x1 + x2) // 2, y2),
            }
        )

    return detections
