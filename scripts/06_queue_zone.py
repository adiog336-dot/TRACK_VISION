"""Milestone 6 verification script: Checkout queue zone polygon & threshold alert on CUDA."""

import math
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
CONF_THRESHOLD = 0.50
MIN_BOX_AREA = 3500  # Ignore tiny false positives (e.g., isolated hands/arms)

# Configurable virtual counting line (default: vertical line at x=320 for desk webcam testing)
LINE_START = (320, 0)
LINE_END = (320, 640)
LINE_BUFFER_PX = 12
COOLDOWN_SECONDS = 1.5
TRACK_STALE_SECONDS = 5.0
HIGHLIGHT_DURATION_SECONDS = 0.4

# Configurable checkout queue polygon (right-side region of 640x640 frame)
CHECKOUT_ZONE_POLYGON = np.array(
    [[380, 140], [620, 140], [620, 580], [380, 580]],
    dtype=np.int32,
)
QUEUE_ALERT_THRESHOLD = 2  # Default 2 for desk testing; set to 5 for store deployment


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


class LineCounter:
    """Tracks directional crossings over a configurable 2D virtual line with debounce."""

    def __init__(
        self,
        line_start: tuple[int, int] = LINE_START,
        line_end: tuple[int, int] = LINE_END,
        buffer_px: int = LINE_BUFFER_PX,
        cooldown_seconds: float = COOLDOWN_SECONDS,
        stale_seconds: float = TRACK_STALE_SECONDS,
    ) -> None:
        self.line_start = line_start
        self.line_end = line_end
        self.buffer_px = buffer_px
        self.cooldown_seconds = cooldown_seconds
        self.stale_seconds = stale_seconds

        dx = line_end[0] - line_start[0]
        dy = line_end[1] - line_start[1]
        self._line_len = math.hypot(dx, dy)
        if self._line_len == 0:
            raise ValueError("LINE_START and LINE_END must be distinct points.")

        self.entries = 0
        self.exits = 0
        self.highlight_until = 0.0
        self._prev_side: dict[int, int] = {}
        self._last_counted: dict[int, float] = {}
        self._last_seen: dict[int, float] = {}

    @property
    def occupancy(self) -> int:
        """Current occupancy floored at 0."""
        return max(0, self.entries - self.exits)

    def reset(self) -> None:
        """Reset entry/exit counters while keeping current track positions."""
        self.entries = 0
        self.exits = 0
        self.highlight_until = 0.0
        self._last_counted.clear()

    def _signed_distance(self, point: tuple[int, int]) -> float:
        """Signed perpendicular distance (px) from point to the directed counting line."""
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        px, py = point
        return ((px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)) / self._line_len

    def update(self, tracks: list[tuple[int, tuple[int, int]]], now: float) -> None:
        """Update crossing state for active (track_id, anchor_xy) pairs and prune stale IDs."""
        for track_id, anchor in tracks:
            self._last_seen[track_id] = now
            dist = self._signed_distance(anchor)

            if abs(dist) <= self.buffer_px:
                continue

            current_side = 1 if dist > 0 else -1
            prev_side = self._prev_side.get(track_id)

            if prev_side is not None and current_side != prev_side:
                last_time = self._last_counted.get(track_id, -1e9)
                if now - last_time >= self.cooldown_seconds:
                    if prev_side == -1 and current_side == 1:
                        self.entries += 1
                    else:
                        self.exits += 1
                    self._last_counted[track_id] = now
                    self.highlight_until = now + HIGHLIGHT_DURATION_SECONDS

            self._prev_side[track_id] = current_side

        self._cleanup_stale(now)

    def _cleanup_stale(self, now: float) -> None:
        """Remove track IDs that have left the frame for longer than stale_seconds."""
        stale_ids = [
            tid for tid, seen_at in self._last_seen.items()
            if now - seen_at > self.stale_seconds
        ]
        for tid in stale_ids:
            self._last_seen.pop(tid, None)
            self._prev_side.pop(tid, None)
            self._last_counted.pop(tid, None)


def process_and_draw_tracks(
    frame: np.ndarray,
    result,
    zone_polygon: np.ndarray,
) -> tuple[list[tuple[int, tuple[int, int]]], int]:
    """Draw tracked persons, highlight those in the checkout zone, and return tracks + queue_size."""
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return [], 0

    xyxy_list = boxes.xyxy.int().tolist()
    track_ids = boxes.id.int().tolist()
    confidences = boxes.conf.tolist()
    active_tracks: list[tuple[int, tuple[int, int]]] = []
    queue_size = 0

    for (x1, y1, x2, y2), track_id, conf in zip(xyxy_list, track_ids, confidences):
        if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA:
            continue

        foot_anchor = ((x1 + x2) // 2, y2)
        in_queue = cv2.pointPolygonTest(zone_polygon, foot_anchor, False) >= 0
        if in_queue:
            queue_size += 1

        box_color = (0, 140, 255) if in_queue else (0, 220, 0)
        dot_color = (0, 255, 255) if in_queue else (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        label = f"ID {track_id} {conf:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_y = max(y1, text_h + 8)
        cv2.rectangle(
            frame,
            (x1, label_y - text_h - 8),
            (x1 + text_w + 6, label_y + baseline - 4),
            box_color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 3, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.circle(frame, foot_anchor, 6, dot_color, -1)
        active_tracks.append((track_id, foot_anchor))

    return active_tracks, queue_size


def draw_checkout_zone(
    frame: np.ndarray,
    zone_polygon: np.ndarray,
    queue_alert: bool,
) -> None:
    """Draw semi-transparent checkout queue polygon that turns red on alert."""
    zone_color = (0, 0, 220) if queue_alert else (0, 200, 100)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone_polygon], zone_color)
    cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
    cv2.polylines(frame, [zone_polygon], isClosed=True, color=zone_color, thickness=2)

    top_left = zone_polygon[0]
    cv2.putText(
        frame,
        "CHECKOUT ZONE",
        (int(top_left[0]) + 8, int(top_left[1]) + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_overlay(
    frame: np.ndarray,
    counter: LineCounter,
    queue_size: int,
    queue_alert: bool,
    fps: float,
    now: float,
) -> None:
    """Draw virtual line, status banner, and live KPI HUD."""
    highlighted = now < counter.highlight_until
    line_color = (0, 255, 255) if highlighted else (255, 180, 0)
    line_thickness = 4 if highlighted else 2
    cv2.line(frame, counter.line_start, counter.line_end, line_color, line_thickness)

    mid_x = (counter.line_start[0] + counter.line_end[0]) // 2
    mid_y = (counter.line_start[1] + counter.line_end[1]) // 2
    cv2.putText(
        frame,
        "<- EXIT",
        (max(10, mid_x - 115), mid_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 140, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "ENTRY ->",
        (min(TARGET_SIZE - 120, mid_x + 12), mid_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 120),
        2,
        cv2.LINE_AA,
    )

    # Top-left KPI HUD
    hud_lines = [
        f"Entries:    {counter.entries}",
        f"Exits:      {counter.exits}",
        f"Occupancy:  {counter.occupancy}",
        f"Queue Size: {queue_size} / {QUEUE_ALERT_THRESHOLD}",
        f"FPS:        {fps:.1f}",
    ]
    cv2.rectangle(frame, (8, 8), (225, 142), (20, 20, 20), -1)
    for idx, text in enumerate(hud_lines):
        cv2.putText(
            frame,
            text,
            (16, 30 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Top-right queue status banner
    banner_color = (0, 0, 210) if queue_alert else (0, 165, 60)
    banner_text = "QUEUE ALERT" if queue_alert else "QUEUE NORMAL"
    cv2.rectangle(frame, (TARGET_SIZE - 230, 8), (TARGET_SIZE - 8, 52), banner_color, -1)
    cv2.putText(
        frame,
        banner_text,
        (TARGET_SIZE - 214, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "[r] Reset  [q] Quit",
        (12, TARGET_SIZE - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def main() -> int:
    """Run live ByteTrack entry/exit counter + checkout queue zone monitor on webcam 0."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Milestone 6 requires GPU inference on device=0.")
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

    counter = LineCounter()
    window_name = "Milestone 6 - Queue Zone & Alert (Press 'r' to reset, 'q' to quit)"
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

            results = model.track(
                frame,
                tracker="bytetrack.yaml",
                persist=True,
                classes=[0],
                conf=CONF_THRESHOLD,
                imgsz=TARGET_SIZE,
                device=0,
                verbose=False,
            )

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            fps = 1.0 / dt

            active_tracks, queue_size = process_and_draw_tracks(
                frame, results[0], CHECKOUT_ZONE_POLYGON
            )
            queue_alert = queue_size >= QUEUE_ALERT_THRESHOLD
            counter.update(active_tracks, now)

            draw_checkout_zone(frame, CHECKOUT_ZONE_POLYGON, queue_alert)
            draw_overlay(frame, counter, queue_size, queue_alert, fps, now)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                counter.reset()
                print("Counts reset to 0.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(
        f"Session ended | Entries: {counter.entries}, "
        f"Exits: {counter.exits}, Occupancy: {counter.occupancy}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
