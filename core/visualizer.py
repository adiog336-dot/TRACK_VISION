"""OpenCV frame annotations for tracked persons, virtual line, and checkout zone."""

import cv2
import numpy as np

import config
from core.analytics import LineCounter


def draw_tracks(frame: np.ndarray, detections: list[dict]) -> None:
    """Draw bounding boxes, ID + confidence labels, and bottom-center foot anchors."""
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        track_id = det["track_id"]
        conf = det["conf"]
        anchor = det["anchor"]
        in_queue = det.get("in_queue", False)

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
        cv2.circle(frame, anchor, 6, dot_color, -1)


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


def draw_counting_line(
    frame: np.ndarray,
    counter: LineCounter,
    now: float,
) -> None:
    """Draw virtual counting line with directional labels and crossing highlight."""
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
        (min(config.TARGET_SIZE - 120, mid_x + 12), mid_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 120),
        2,
        cv2.LINE_AA,
    )


def annotate_frame(
    frame: np.ndarray,
    detections: list[dict],
    counter: LineCounter,
    queue_alert: bool,
    now: float,
    zone_polygon: np.ndarray = config.CHECKOUT_ZONE_POLYGON,
) -> np.ndarray:
    """Apply all visual overlays to a 640x640 BGR frame."""
    draw_checkout_zone(frame, zone_polygon, queue_alert)
    draw_counting_line(frame, counter, now)
    draw_tracks(frame, detections)
    return frame
