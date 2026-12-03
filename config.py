"""Central configuration for Retail People Counter & Checkout Queue Monitor."""

from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "yolo26n.pt"
SESSION_LOG_PATH = PROJECT_ROOT / "data" / "session_log.csv"

# Video & inference settings
CAMERA_INDEX = 0
TARGET_SIZE = 640
DEFAULT_CONF_THRESHOLD = 0.35
MIN_BOX_AREA = 3500  # Ignore tiny false positives (e.g., isolated hands/arms)

# Virtual counting line (vertical at x=320 for desk testing)
LINE_START = (320, 0)
LINE_END = (320, 640)
LINE_BUFFER_PX = 12
COOLDOWN_SECONDS = 1.5
TRACK_STALE_SECONDS = 5.0
HIGHLIGHT_DURATION_SECONDS = 0.4

# Checkout queue zone polygon (right-side region of 640x640 frame)
CHECKOUT_ZONE_POLYGON = np.array(
    [[380, 140], [620, 140], [620, 580], [380, 580]],
    dtype=np.int32,
)
DEFAULT_QUEUE_ALERT_THRESHOLD = 2  # Default 2 for desk testing; set to 5 for store deployment

# Logging & chart sampling interval (seconds)
LOG_INTERVAL_SECONDS = 1.0
MAX_CHART_POINTS = 120
