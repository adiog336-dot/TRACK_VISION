"""Analytics engine: virtual line crossing with debounce and checkout zone counting."""

import math

import cv2
import numpy as np

import config


class LineCounter:
    """Tracks directional crossings over a configurable 2D virtual line with debounce."""

    def __init__(
        self,
        line_start: tuple[int, int] = config.LINE_START,
        line_end: tuple[int, int] = config.LINE_END,
        buffer_px: int = config.LINE_BUFFER_PX,
        cooldown_seconds: float = config.COOLDOWN_SECONDS,
        stale_seconds: float = config.TRACK_STALE_SECONDS,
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

    def reset(self) -> None:
        """Reset entry/exit counters and crossing state."""
        self.entries = 0
        self.exits = 0
        self.highlight_until = 0.0
        self._prev_side.clear()
        self._last_counted.clear()
        self._last_seen.clear()

    def _signed_distance(self, point: tuple[int, int]) -> float:
        """Signed perpendicular distance (px) from point to the directed counting line."""
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        px, py = point
        return ((px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)) / self._line_len

    def update(self, detections: list[dict], now: float) -> None:
        """Update crossing state for active detections and prune stale IDs."""
        for det in detections:
            track_id = det["track_id"]
            anchor = det["anchor"]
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
                    self.highlight_until = now + config.HIGHLIGHT_DURATION_SECONDS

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


def evaluate_queue_zone(
    detections: list[dict],
    zone_polygon: np.ndarray = config.CHECKOUT_ZONE_POLYGON,
    queue_threshold: int = config.DEFAULT_QUEUE_ALERT_THRESHOLD,
) -> tuple[int, bool]:
    """Tag each detection with in_queue and return (queue_size, queue_alert)."""
    queue_size = 0
    for det in detections:
        in_queue = cv2.pointPolygonTest(zone_polygon, det["anchor"], False) >= 0
        det["in_queue"] = in_queue
        if in_queue:
            queue_size += 1

    return queue_size, queue_size >= queue_threshold
