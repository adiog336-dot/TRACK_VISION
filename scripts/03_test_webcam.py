"""Milestone 3 verification script: Live webcam person detection on CUDA at 640x640."""

from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"
TARGET_SIZE = 640


def letterbox_square(
    frame: np.ndarray,
    target_size: int = TARGET_SIZE,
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


def main() -> int:
    """Run live YOLO26n person-only detection on webcam 0 using CUDA."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Milestone 3 requires GPU inference on device=0.")
        return 1

    model_source = str(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else "yolo26n.pt"
    print(f"Loading model: {model_source}")
    model = YOLO(model_source)
    model.to("cuda:0")
    print(f"Device confirmed: {model.device} ({torch.cuda.get_device_name(0)})")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam index 0.")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    window_name = "Milestone 3 - Live YOLO26n Person Detection (Press 'q' to quit)"
    printed_shape = False
    prev_time = time.perf_counter()

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from webcam.")
                return 1

            frame = letterbox_square(raw_frame, TARGET_SIZE)
            if not printed_shape:
                print(f"Confirmed frame shape: {frame.shape}")
                printed_shape = True

            results = model.predict(
                source=frame,
                imgsz=TARGET_SIZE,
                device=0,
                classes=[0],
                conf=0.25,
                verbose=False,
            )
            annotated = results[0].plot()

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            fps = 1.0 / dt

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Webcam released cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
