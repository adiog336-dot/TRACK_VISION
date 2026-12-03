"""CSV session logging utilities."""

import csv
from datetime import datetime
from pathlib import Path

import config

CSV_HEADERS = ["timestamp", "entries", "exits", "queue_size"]


def init_csv_log(log_path: Path = config.SESSION_LOG_PATH) -> None:
    """Create or reset the session CSV log with headers."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADERS)


def append_csv_row(
    entries: int,
    exits: int,
    queue_size: int,
    log_path: Path = config.SESSION_LOG_PATH,
    timestamp: str | None = None,
) -> None:
    """Append a single timestamped metrics row to the session CSV log."""
    if not log_path.exists():
        init_csv_log(log_path)

    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([ts, entries, exits, queue_size])


def save_history_csv(history: list[dict], log_path: Path = config.SESSION_LOG_PATH) -> Path:
    """Write the full in-memory session history to CSV and return the path."""
    init_csv_log(log_path)
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in history:
            writer.writerow(
                [
                    row["timestamp"],
                    row["entries"],
                    row["exits"],
                    row["queue_size"],
                ]
            )
    return log_path
