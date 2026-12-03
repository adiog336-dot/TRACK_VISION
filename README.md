# Retail People Counter & Checkout Queue Monitor

Real-time **people counting** (directional entries/exits) and **checkout queue monitoring** with automated threshold alerts, built with **YOLO26n**, **ByteTrack**, **OpenCV**, and **Streamlit** on **CUDA (NVIDIA RTX 3050)**.

---

## Overview: What It Does & How It Works

This system turns a standard webcam or recorded video feed into a live retail analytics pipeline:

1. **640×640 Letterbox Preprocessing (`core/detector.py`)**
   Captures frames from a webcam or uploaded media and letterbox-pads them to `640×640` without stretching or distorting aspect ratios.
2. **Person-Only GPU Detection & Persistent Tracking (`YOLO26n` + `ByteTrack`)**
   Runs `yolo26n.pt` on `cuda:0` filtered strictly to COCO class `0` (`person`), with a minimum bounding-box area filter (`MIN_BOX_AREA`) to ignore small false positives, and assigns persistent `track_id`s across frames via ByteTrack (`persist=True`).
3. **Bottom-Center Foot Anchor (`((x1 + x2) // 2, y2)`)**
   Instead of using the bounding-box center (which shifts with angled or overhead cameras), all line-crossing and queue-zone checks use the person's bottom-center foot anchor.
4. **Virtual Line Entry/Exit Counting (`core/analytics.py`)**
   Tracks which side of a configurable 2D virtual line each `track_id` is on. Crossing from one side to the other increments **Entries** or **Exits**, protected by a neutral pixel buffer (`LINE_BUFFER_PX`) and per-ID cooldown (`COOLDOWN_SECONDS`) so people standing or swaying on the line are never double-counted.
5. **Checkout Queue Zone & Alerting (`core/analytics.py`)**
   Uses `cv2.pointPolygonTest` to count how many tracked people have their foot anchor inside the checkout polygon (**Queue Size**). When `queue_size >= threshold`, the zone turns red and triggers a **QUEUE ALERT** banner.
6. **Live Streamlit Dashboard & CSV Logging (`app.py`, `core/logger.py`)**
   Streams the annotated `640×640` feed with live KPI cards, a real-time trend chart, interactive sliders, media upload (video or photo), and downloadable session logs (`data/session_log.csv`).

---

## Pipeline Architecture

```text
Webcam / Uploaded Video or Photo
        │
        ▼
640x640 Letterbox Padding (OpenCV)
        │
        ▼
YOLO26n (yolo26n.pt on cuda:0, class=0 person)
        │
        ▼
ByteTrack (persist=True -> track_id, bbox, conf, foot_anchor)
        │
        ├──► LineCounter (side-change + buffer + cooldown) ──► Entries / Exits
        │
        └──► Checkout Polygon Check (cv2.pointPolygonTest)  ──► Queue Size & Alert
        │
        ▼
Streamlit Dashboard (Live Video, KPIs, Alert Banner, Trend Chart, CSV Export)
```

---

## Project Structure

```text
vision/
├── app.py                     # Streamlit dashboard entry point
├── config.py                  # Camera, line coords, checkout polygon, and thresholds
├── requirements.txt           # Python dependencies (CUDA PyTorch + Ultralytics + Streamlit)
├── core/
│   ├── __init__.py
│   ├── detector.py            # 640x640 letterbox, YOLO26n CUDA loader, ByteTrack/detect wrappers
│   ├── analytics.py           # LineCounter (debounce/cooldown) & checkout zone evaluation
│   ├── visualizer.py          # Draws boxes, IDs, foot anchors, virtual line, and queue zone
│   └── logger.py              # Appends and exports session metrics to data/session_log.csv
├── scripts/
│   ├── 01_check_env.py        # Verify PyTorch CUDA, YOLO26n loading, and webcam
│   ├── 02_test_image.py       # Single-image YOLO26n person detection on CUDA
│   ├── 03_test_webcam.py      # Live 640x640 webcam detection with FPS
│   ├── 04_track_webcam.py     # Live ByteTrack persistent IDs + foot anchors
│   ├── 05_line_counter.py     # Standalone virtual line entry/exit counter
│   ├── 06_queue_zone.py       # Standalone entry/exit + checkout queue zone & alert
│   └── 08_evaluate_clips.py   # Record test clips & evaluate ByteTrack vs BoT-SORT offline
├── models/                    # Store yolo26n.pt (or custom fine-tuned best.pt)
├── data/                      # Session CSV logs, uploaded media, test clips, evaluation reports
└── logs/                      # Additional exported logs
```

---

## Prerequisites

- **OS:** Windows 10/11 (or Linux with minor venv activation differences)
- **Python:** 3.10 or 3.11
- **GPU:** NVIDIA GPU with updated drivers (tested on **RTX 3050** with CUDA 12.4)
- **Webcam:** Optional for live mode (you can also upload `.mp4` videos or photos in the UI)

---

## Installation & Setup

Run these commands in **Windows PowerShell** from the project root:

```powershell
# 1. Clone the repository
git clone <your-repo-url>
cd vision

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install CUDA-enabled PyTorch FIRST (before ultralytics)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install remaining dependencies + lap (for ByteTrack)
pip install -r requirements.txt
pip install lap
```

> **Note:** Installing CUDA-enabled PyTorch *before* `ultralytics` prevents `pip` from defaulting to a CPU-only PyTorch build on Windows.

---

## How to Run & Use

### 1. Launch the Streamlit Dashboard (Recommended)

```powershell
streamlit run app.py
```

In the dashboard sidebar:
- **Video Source:** Choose **Webcam (0)** for live monitoring, or **Upload Video / Photo** to drag-and-drop any `.mp4`, `.avi`, `.mov`, `.mkv`, `.jpg`, `.png`, or `.webp` file.
- **Start Camera / Stop Camera:** Starts processing and cleanly releases `cv2.VideoCapture` when stopped.
- **Reset Counters:** Resets `Entries`, `Exits`, trend history, and `data/session_log.csv`.
- **Queue Alert Threshold (`1–15`):** Sets how many people in the checkout zone trigger the red **QUEUE ALERT** banner.
- **Confidence Threshold (`0.15–0.85`):** Adjusts YOLO26n detection sensitivity.
- **Save CSV Now / Download Session CSV:** Exports `timestamp, entries, exits, queue_size` to `session_log.csv`.

---

### 2. Run Standalone Verification Scripts

Each milestone script can also be run directly from the terminal:

```powershell
# Verify CUDA GPU, YOLO26n loading, and webcam
python scripts/01_check_env.py

# Test person-only detection on a single image (or auto-capture 1 webcam frame)
python scripts/02_test_image.py

# Test live 640x640 webcam detection
python scripts/03_test_webcam.py

# Test ByteTrack persistent IDs + foot anchors
python scripts/04_track_webcam.py

# Test virtual line entry/exit counting ('r' to reset, 'q' to quit)
python scripts/05_line_counter.py

# Test entry/exit counting + checkout queue zone alert ('r' to reset, 'q' to quit)
python scripts/06_queue_zone.py
```

---

### 3. Record Test Clips & Compare Trackers (ByteTrack vs. BoT-SORT)

Use `scripts/08_evaluate_clips.py` to record identical `640×640` footage and benchmark trackers against your manual ground-truth counts:

```powershell
# 1. Record a 20-second raw 640x640 clip from webcam 0
python scripts/08_evaluate_clips.py --record-clip --duration 20 --out data/test_clips/test_01.mp4

# 2. Evaluate ByteTrack against your manual counts
python scripts/08_evaluate_clips.py --video data/test_clips/test_01.mp4 --tracker bytetrack.yaml --true-entries 3 --true-exits 2 --true-peak-queue 2

# 3. Evaluate BoT-SORT on the exact same clip
python scripts/08_evaluate_clips.py --video data/test_clips/test_01.mp4 --tracker botsort.yaml --true-entries 3 --true-exits 2 --true-peak-queue 2
```

Every evaluation run prints `Entries`, `Exits`, `Peak Queue Size`, error deltas, `Unique Track IDs`, and `Average FPS`, and appends the results to `data/evaluation_report.csv` for side-by-side comparison. Add `--show` to watch the annotated playback during evaluation.

---

## Customizing for Your Camera Setup

Edit [config.py](config.py) to match your store or camera angle:
- `LINE_START` / `LINE_END`: Coordinates `(x, y)` of the virtual entrance/exit line on the `640×640` frame.
- `CHECKOUT_ZONE_POLYGON`: Polygon vertices defining the checkout queue area.
- `DEFAULT_QUEUE_ALERT_THRESHOLD`: Set to `2` for desk testing or `5` (or higher) for store deployment.
- `MIN_BOX_AREA`: Minimum bounding-box pixel area to filter out partial-limb false positives.

---

## License

This project uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under **AGPL-3.0** (or Ultralytics Enterprise License). Review those terms if you plan to distribute or deploy this project commercially.
