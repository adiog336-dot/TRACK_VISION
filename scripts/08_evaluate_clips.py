"""Milestone 8: Offline evaluation harness & tracker comparison (ByteTrack vs BoT-SORT)."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from core.analytics import LineCounter, evaluate_queue_zone
from core.detector import letterbox_square, load_yolo_model, track_persons
from core.visualizer import annotate_frame


TEST_CLIPS_DIR = PROJECT_ROOT / "data" / "test_clips"
REPORT_PATH = PROJECT_ROOT / "data" / "evaluation_report.csv"
REPORT_HEADERS = [
    "timestamp",
    "video",
    "tracker",
    "conf",
    "frames",
    "avg_fps",
    "unique_track_ids",
    "sys_entries",
    "true_entries",
    "entries_delta",
    "sys_exits",
    "true_exits",
    "exits_delta",
    "sys_peak_queue",
    "true_peak_queue",
    "peak_queue_delta",
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for clip recording or offline tracker evaluation."""
    parser = argparse.ArgumentParser(
        description="Record 640x640 test clips or evaluate trackers against manual counts."
    )
    parser.add_argument(
        "--record-clip",
        action="store_true",
        help="Record a 640x640 test clip from webcam 0 into data/test_clips/.",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=20,
        help="Recording duration in seconds when using --record-clip (default: 20).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output .mp4 path for --record-clip.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path to recorded .mp4 clip for offline evaluation.",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        choices=["bytetrack.yaml", "botsort.yaml"],
        help="Ultralytics tracker config to evaluate (default: bytetrack.yaml).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=config.DEFAULT_CONF_THRESHOLD,
        help=f"Confidence threshold (default: {config.DEFAULT_CONF_THRESHOLD}).",
    )
    parser.add_argument("--true-entries", type=int, default=None, help="Manual entry count.")
    parser.add_argument("--true-exits", type=int, default=None, help="Manual exit count.")
    parser.add_argument(
        "--true-peak-queue", type=int, default=None, help="Manual peak queue size."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated frames during evaluation (press 'q' to abort early).",
    )
    return parser.parse_args()


def record_clip(duration_sec: int, out_path: Path | None) -> int:
    """Record a raw 640x640 letterbox-padded .mp4 clip from webcam 0."""
    TEST_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = TEST_CLIPS_DIR / f"clip_{stamp}.mp4"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open webcam index 0.")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    target_fps = 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(out_path), fourcc, target_fps, (config.TARGET_SIZE, config.TARGET_SIZE)
    )

    print(f"Recording {duration_sec}s raw 640x640 clip to: {out_path}")
    print("Press 'q' in the preview window to stop early.")
    start_time = time.perf_counter()

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from webcam.")
                return 1

            frame = letterbox_square(raw_frame, config.TARGET_SIZE)
            writer.write(frame)

            elapsed = time.perf_counter() - start_time
            remaining = max(0.0, duration_sec - elapsed)
            preview = frame.copy()
            cv2.putText(
                preview,
                f"REC {remaining:4.1f}s left  [q] Stop",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Milestone 8 - Record Test Clip", preview)

            if elapsed >= duration_sec or (cv2.waitKey(1) & 0xFF == ord("q")):
                break
    finally:
        writer.release()
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved test clip: {out_path}")
    return 0


def format_metric(name: str, system_val: int, manual_val: int | None) -> tuple[str, str]:
    """Return formatted summary line and CSV delta string."""
    if manual_val is None:
        return f"  {name:<18} System: {system_val:<4} | Manual: N/A   | Delta: N/A", ""
    delta = system_val - manual_val
    return (
        f"  {name:<18} System: {system_val:<4} | Manual: {manual_val:<5} | Delta: {delta:+d}",
        str(delta),
    )


def append_report(row: list) -> None:
    """Append one evaluation run to data/evaluation_report.csv."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = REPORT_PATH.exists()
    with REPORT_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(REPORT_HEADERS)
        writer.writerow(row)


def evaluate_video(args: argparse.Namespace) -> int:
    """Run deterministic frame-by-frame evaluation on a recorded video clip."""
    if args.video is None:
        print("ERROR: --video <path> is required unless --record-clip is set.")
        return 1
    if not args.video.exists():
        print(f"ERROR: Video file not found: {args.video}")
        return 1

    model = load_yolo_model(config.MODEL_PATH)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"ERROR: Could not open video file: {args.video}")
        return 1

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps <= 0:
        video_fps = 30.0

    counter = LineCounter()
    unique_ids: set[int] = set()
    peak_queue_size = 0
    frame_count = 0
    eval_start = time.perf_counter()

    print(f"Evaluating: {args.video} | Tracker: {args.tracker} | Conf: {args.conf}")

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break

            frame_count += 1
            sim_now = frame_count / video_fps
            frame = letterbox_square(raw_frame, config.TARGET_SIZE)

            detections = track_persons(
                model,
                frame,
                conf=args.conf,
                imgsz=config.TARGET_SIZE,
                tracker=args.tracker,
            )
            for det in detections:
                unique_ids.add(det["track_id"])

            counter.update(detections, sim_now)
            queue_size, queue_alert = evaluate_queue_zone(
                detections,
                zone_polygon=config.CHECKOUT_ZONE_POLYGON,
                queue_threshold=config.DEFAULT_QUEUE_ALERT_THRESHOLD,
            )
            peak_queue_size = max(peak_queue_size, queue_size)

            if args.show:
                annotated = annotate_frame(
                    frame,
                    detections,
                    counter,
                    queue_alert,
                    sim_now,
                    zone_polygon=config.CHECKOUT_ZONE_POLYGON,
                )
                cv2.imshow(f"Eval ({args.tracker}) - Press 'q' to stop", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()

    total_time = max(time.perf_counter() - eval_start, 1e-6)
    avg_fps = frame_count / total_time

    entries_line, entries_delta = format_metric(
        "Entries", counter.entries, args.true_entries
    )
    exits_line, exits_delta = format_metric(
        "Exits", counter.exits, args.true_exits
    )
    queue_line, queue_delta = format_metric(
        "Peak Queue Size", peak_queue_size, args.true_peak_queue
    )

    print("\n=== Milestone 8 Evaluation Summary ===")
    print(f"  Video:             {args.video.name}")
    print(f"  Tracker:           {args.tracker}")
    print(f"  Frames processed:  {frame_count}")
    print(f"  Average FPS:       {avg_fps:.1f}")
    print(f"  Unique Track IDs:  {len(unique_ids)}")
    print(entries_line)
    print(exits_line)
    print(queue_line)

    append_report(
        [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            str(args.video),
            args.tracker,
            args.conf,
            frame_count,
            f"{avg_fps:.2f}",
            len(unique_ids),
            counter.entries,
            "" if args.true_entries is None else args.true_entries,
            entries_delta,
            counter.exits,
            "" if args.true_exits is None else args.true_exits,
            exits_delta,
            peak_queue_size,
            "" if args.true_peak_queue is None else args.true_peak_queue,
            queue_delta,
        ]
    )
    print(f"\nAppended run to: {REPORT_PATH}")
    return 0


def main() -> int:
    """Entry point for clip recording or offline evaluation."""
    args = parse_args()
    if args.record_clip:
        return record_clip(args.duration, args.out)
    return evaluate_video(args)


if __name__ == "__main__":
    sys.exit(main())
