"""Milestone 7: Streamlit Live Retail People Counter & Checkout Queue Monitor."""

from datetime import datetime
from pathlib import Path
import time

import cv2
import pandas as pd
import streamlit as st

import config
from core.analytics import LineCounter, evaluate_queue_zone
from core.detector import detect_persons, letterbox_square, load_yolo_model, track_persons
from core.logger import append_csv_row, init_csv_log, save_history_csv
from core.visualizer import annotate_frame


st.set_page_config(
    page_title="Retail People Counter & Queue Monitor",
    layout="wide",
)


@st.cache_resource
def get_model():
    """Load and cache YOLO26n on CUDA device 0 across Streamlit reruns."""
    return load_yolo_model(config.MODEL_PATH)


def init_session_state() -> None:
    """Initialize all Streamlit session state variables once at startup."""
    if "running" not in st.session_state:
        st.session_state.running = False
    if "counter" not in st.session_state:
        st.session_state.counter = LineCounter()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_log_time" not in st.session_state:
        st.session_state.last_log_time = 0.0
    if "last_queue_size" not in st.session_state:
        st.session_state.last_queue_size = 0
    if "last_fps" not in st.session_state:
        st.session_state.last_fps = 0.0


def render_banner(placeholder, queue_size: int, threshold: int) -> None:
    """Render prominent red/green queue status banner."""
    if queue_size >= threshold:
        placeholder.error(
            f"**QUEUE ALERT:** {queue_size} people in checkout zone (Threshold: {threshold})"
        )
    else:
        placeholder.success(
            f"**QUEUE NORMAL:** {queue_size} people in checkout zone (Threshold: {threshold})"
        )


def render_kpis(
    placeholder,
    counter: LineCounter,
    queue_size: int,
    fps: float,
) -> None:
    """Render the 4 live KPI metric cards inside a single placeholder."""
    with placeholder.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Entries", counter.entries)
        c2.metric("Total Exits", counter.exits)
        c3.metric("Checkout Queue Size", queue_size)
        c4.metric("FPS", f"{fps:.1f}")


def render_chart(placeholder, history: list[dict]) -> None:
    """Render live Queue Size trend chart."""
    if not history:
        placeholder.info("Trend chart will populate once the camera is running.")
        return

    df = pd.DataFrame(history).tail(config.MAX_CHART_POINTS)
    chart_df = df.set_index("time_label")[["queue_size"]].rename(
        columns={"queue_size": "Queue Size"}
    )
    placeholder.line_chart(chart_df)


def main() -> None:
    """Run the Streamlit Retail People Counter & Queue Monitor dashboard."""
    init_session_state()

    st.title("Retail People Counter & Checkout Queue Monitor")

    try:
        model = get_model()
    except Exception as exc:
        st.error(f"Failed to load YOLO26n on CUDA: {exc}")
        st.stop()

    # Sidebar controls
    with st.sidebar:
        st.header("Controls")

        source_mode = st.radio(
            "Video Source",
            options=["Webcam (0)", "Upload Video / Photo"],
            index=0,
        )
        uploaded_file = None
        if source_mode == "Upload Video / Photo":
            uploaded_file = st.file_uploader(
                "Choose a video or photo",
                type=["mp4", "avi", "mov", "mkv", "jpg", "jpeg", "png", "bmp", "webp"],
            )

        col_start, col_stop = st.columns(2)
        if col_start.button("Start Camera", use_container_width=True, type="primary"):
            st.session_state.running = True
        if col_stop.button("Stop Camera", use_container_width=True):
            st.session_state.running = False

        if st.button("Reset Counters", use_container_width=True):
            st.session_state.counter.reset()
            st.session_state.history.clear()
            st.session_state.last_log_time = 0.0
            st.session_state.last_queue_size = 0
            st.session_state.last_fps = 0.0
            init_csv_log(config.SESSION_LOG_PATH)

        st.divider()
        queue_threshold = st.slider(
            "Queue Alert Threshold",
            min_value=1,
            max_value=15,
            value=config.DEFAULT_QUEUE_ALERT_THRESHOLD,
            step=1,
        )
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.15,
            max_value=0.85,
            value=config.DEFAULT_CONF_THRESHOLD,
            step=0.05,
        )

        st.divider()
        st.subheader("Session Log")
        if st.button("Save CSV Now", use_container_width=True):
            saved_path = save_history_csv(st.session_state.history, config.SESSION_LOG_PATH)
            st.success(f"Saved to {saved_path.relative_to(config.PROJECT_ROOT)}")

        csv_data = (
            config.SESSION_LOG_PATH.read_bytes()
            if config.SESSION_LOG_PATH.exists()
            else b"timestamp,entries,exits,queue_size\n"
        )
        st.download_button(
            label="Download Session CSV",
            data=csv_data,
            file_name="session_log.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Dashboard placeholders (never duplicated across frames)
    banner_placeholder = st.empty()
    kpi_placeholder = st.empty()
    col_video, col_chart = st.columns([3, 2])
    with col_video:
        st.subheader("Live Feed (640x640)")
        video_placeholder = st.empty()
    with col_chart:
        st.subheader("Queue Size Trend")
        chart_placeholder = st.empty()

    counter: LineCounter = st.session_state.counter

    if not st.session_state.running:
        render_banner(banner_placeholder, st.session_state.last_queue_size, queue_threshold)
        render_kpis(
            kpi_placeholder,
            counter,
            st.session_state.last_queue_size,
            st.session_state.last_fps,
        )
        video_placeholder.info("Click **Start Camera** in the sidebar to begin monitoring.")
        render_chart(chart_placeholder, st.session_state.history)
        return

    # Open video or image source
    if source_mode == "Upload Video / Photo":
        if uploaded_file is None:
            st.session_state.running = False
            video_placeholder.warning("Please upload a video or photo in the sidebar first.")
            return

        ext = Path(uploaded_file.name).suffix.lower()
        temp_media_path = config.PROJECT_ROOT / "data" / f"_uploaded_media{ext}"
        temp_media_path.parent.mkdir(parents=True, exist_ok=True)
        temp_media_path.write_bytes(uploaded_file.getvalue())

        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if ext in image_exts:
            raw_image = cv2.imread(str(temp_media_path))
            if raw_image is None:
                st.session_state.running = False
                st.error("Could not decode the uploaded image.")
                return

            t0 = time.perf_counter()
            frame = letterbox_square(raw_image, config.TARGET_SIZE)
            detections = detect_persons(model, frame, conf=conf_threshold)
            now = time.perf_counter()
            fps = 1.0 / max(now - t0, 1e-6)

            queue_size, queue_alert = evaluate_queue_zone(
                detections,
                zone_polygon=config.CHECKOUT_ZONE_POLYGON,
                queue_threshold=queue_threshold,
            )
            st.session_state.last_queue_size = queue_size
            st.session_state.last_fps = fps

            annotated = annotate_frame(
                frame,
                detections,
                counter,
                queue_alert,
                now,
                zone_polygon=config.CHECKOUT_ZONE_POLYGON,
            )
            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            render_banner(banner_placeholder, queue_size, queue_threshold)
            render_kpis(kpi_placeholder, counter, queue_size, fps)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
            render_chart(chart_placeholder, st.session_state.history)
            st.session_state.running = False
            return

        capture_source: int | str = str(temp_media_path)
    else:
        capture_source = config.CAMERA_INDEX

    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        st.session_state.running = False
        st.error(f"Could not open video source: {capture_source}")
        return

    if source_mode == "Webcam (0)":
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not config.SESSION_LOG_PATH.exists():
        init_csv_log(config.SESSION_LOG_PATH)

    prev_time = time.perf_counter()

    try:
        while st.session_state.running:
            ret, raw_frame = cap.read()
            if not ret:
                st.warning("Video stream ended or failed to read frame.")
                st.session_state.running = False
                break

            frame = letterbox_square(raw_frame, config.TARGET_SIZE)
            detections = track_persons(model, frame, conf=conf_threshold)

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            fps = 1.0 / dt

            counter.update(detections, now)
            queue_size, queue_alert = evaluate_queue_zone(
                detections,
                zone_polygon=config.CHECKOUT_ZONE_POLYGON,
                queue_threshold=queue_threshold,
            )

            st.session_state.last_queue_size = queue_size
            st.session_state.last_fps = fps

            annotated = annotate_frame(
                frame,
                detections,
                counter,
                queue_alert,
                now,
                zone_polygon=config.CHECKOUT_ZONE_POLYGON,
            )
            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            render_banner(banner_placeholder, queue_size, queue_threshold)
            render_kpis(kpi_placeholder, counter, queue_size, fps)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            if now - st.session_state.last_log_time >= config.LOG_INTERVAL_SECONDS:
                ts_full = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ts_short = ts_full.split(" ")[1]
                row = {
                    "timestamp": ts_full,
                    "time_label": ts_short,
                    "entries": counter.entries,
                    "exits": counter.exits,
                    "queue_size": queue_size,
                }
                st.session_state.history.append(row)
                append_csv_row(
                    entries=counter.entries,
                    exits=counter.exits,
                    queue_size=queue_size,
                    log_path=config.SESSION_LOG_PATH,
                    timestamp=ts_full,
                )
                st.session_state.last_log_time = now
                render_chart(chart_placeholder, st.session_state.history)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
