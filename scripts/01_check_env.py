"""Milestone 1 verification script: PyTorch CUDA, YOLO26n loading, and webcam feed."""

from pathlib import Path
import sys

import cv2
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"


def check_cuda() -> bool:
    """Verify PyTorch CUDA availability and print GPU details."""
    cuda_available = torch.cuda.is_available()
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available:  {cuda_available}")

    if not cuda_available:
        print("ERROR: CUDA is not available. Ensure CUDA-enabled PyTorch and NVIDIA drivers are installed.")
        return False

    device_count = torch.cuda.device_count()
    print(f"CUDA version:    {torch.version.cuda}")
    print(f"GPU count:       {device_count}")
    for idx in range(device_count):
        print(f"GPU [{idx}]:         {torch.cuda.get_device_name(idx)}")
    return True


def check_yolo_model(model_path: Path = DEFAULT_MODEL_PATH) -> bool:
    """Load YOLO26n and verify it can be placed on GPU (device 0)."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    target = str(model_path) if model_path.exists() else "yolo26n.pt"
    print(f"\nLoading YOLO26n ({target})...")

    try:
        model = YOLO(target)
        if torch.cuda.is_available():
            model.to("cuda:0")
        print(f"YOLO26n loaded successfully (task={model.task}, device={model.device}).")
        return True
    except Exception as exc:
        print(f"ERROR: Failed to load YOLO26n: {exc}")
        return False


def check_webcam(camera_index: int = 0, width: int = 640, height: int = 480) -> bool:
    """Open webcam at 640x480 and display live feed until 'q' is pressed."""
    print(f"\nOpening webcam index {camera_index} at {width}x{height}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"ERROR: Could not open webcam index {camera_index}.")
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Webcam opened ({actual_w}x{actual_h}). Press 'q' in the video window to exit.")

    window_name = "Milestone 1 - Webcam Check (Press 'q' to quit)"
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from webcam.")
                return False

            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Webcam released cleanly.")
    return True


def main() -> int:
    """Run all Milestone 1 environment checks."""
    print("=== Milestone 1: Environment & Hardware Verification ===")
    cuda_ok = check_cuda()
    yolo_ok = check_yolo_model()
    webcam_ok = check_webcam()

    print("\n=== Summary ===")
    print(f"CUDA check:    {'PASS' if cuda_ok else 'FAIL'}")
    print(f"YOLO26n check: {'PASS' if yolo_ok else 'FAIL'}")
    print(f"Webcam check:  {'PASS' if webcam_ok else 'FAIL'}")

    return 0 if (cuda_ok and yolo_ok and webcam_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
