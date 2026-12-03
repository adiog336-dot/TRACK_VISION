"""Milestone 2 verification script: Single-image YOLO26n person detection on CUDA."""

import argparse
from pathlib import Path
import sys

import cv2
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run YOLO26n person-only detection on a single image using CUDA."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to a local test image. If omitted, uses an image in data/ or captures one webcam frame.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for person detections (default: 0.25).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Save the annotated output without opening an OpenCV window.",
    )
    return parser.parse_args()


def find_or_capture_image(image_arg: Path | None) -> tuple[Path, cv2.typing.MatLike]:
    """Load an image from --image, from data/, or capture one frame from webcam 0."""
    if image_arg is not None:
        if not image_arg.exists():
            raise FileNotFoundError(f"Image not found: {image_arg}")
        frame = cv2.imread(str(image_arg))
        if frame is None:
            raise ValueError(f"OpenCV could not decode image: {image_arg}")
        return image_arg, frame

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(DATA_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.name != "annotated_output.jpg":
            frame = cv2.imread(str(path))
            if frame is not None:
                return path, frame

    print("No sample image found in data/. Capturing one frame from webcam index 0...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam index 0 to capture a sample frame.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        # Warm up a few frames so auto-exposure settles
        frame = None
        for _ in range(5):
            ret, candidate = cap.read()
            if ret:
                frame = candidate
        if frame is None:
            raise RuntimeError("Failed to read a frame from webcam index 0.")
    finally:
        cap.release()

    sample_path = DATA_DIR / "sample_frame.jpg"
    cv2.imwrite(str(sample_path), frame)
    print(f"Captured webcam frame saved to: {sample_path}")
    return sample_path, frame


def main() -> int:
    """Load YOLO26n on CUDA, run person-only detection on one image, and save/display result."""
    args = parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Milestone 2 requires GPU inference on device=0.")
        return 1

    model_source = str(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else "yolo26n.pt"
    print(f"Loading model: {model_source}")
    model = YOLO(model_source)
    model.to("cuda:0")
    print(f"Device confirmed: {model.device} ({torch.cuda.get_device_name(0)})")

    try:
        image_path, frame = find_or_capture_image(args.image)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"Running person-only (classes=[0]) inference on: {image_path}")
    results = model.predict(
        source=frame,
        device=0,
        classes=[0],
        conf=args.conf,
        verbose=False,
    )
    result = results[0]
    boxes = result.boxes

    print(f"Inference device used: {model.device}")
    print(f"Persons detected: {len(boxes)}")
    for idx, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        print(f"  [{idx}] class={cls_id} (person), conf={conf:.3f}, bbox=({x1}, {y1}, {x2}, {y2})")

    annotated = result.plot()
    output_path = DATA_DIR / "annotated_output.jpg"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    print(f"Annotated image saved to: {output_path}")

    if not args.no_display:
        window_name = "Milestone 2 - YOLO26n Person Detection (Press any key to close)"
        cv2.imshow(window_name, annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
