"""
DrishtiAI Vision Platform
Enterprise-grade Real-Time Object Detection & Multi-Object Tracking System

दृष्टि  (Drishti) = Vision / Sight in Sanskrit
"""

from __future__ import annotations

import sys
import os
import time
import logging
import threading
from collections import defaultdict
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
for subdir in ("detection", "trackers", "analytics", "utils"):
    sys.path.insert(0, str(ROOT / subdir))

# ── Core imports ──────────────────────────────────────────────────────────────
import streamlit as st
import numpy as np

# Local modules
from detector import DetectionEngine, COCO_CLASSES
from tracker import TrackerFactory, TrackingStats
from analytics import LiveStats, HeatmapGenerator, EventDetector, ResourceMonitor
from renderer import (
    draw_annotations, draw_hud, create_placeholder_frame, frame_to_jpeg, resize_frame
)
from video_source import VideoSource
from exporter import (
    export_detections_csv, export_tracking_log_csv,
    build_session_summary, generate_text_report
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DrishtiAI")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DrishtiAI — Vision Platform",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — Deep navy / sandstone / saffron Indian enterprise theme
# ══════════════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600&family=Rajdhani:wght@300;400;500;600&family=Source+Code+Pro:wght@400;500&display=swap');

/* ── Root Variables ── */
:root {
    --navy:       #0D1520;
    --navy2:      #141E30;
    --navy3:      #1C2A3E;
    --navy4:      #223047;
    --charcoal:   #2A3548;
    --sandstone:  #C8B89A;
    --ivory:      #EDE8DC;
    --saffron:    #E8A045;
    --saffron2:   #D4883A;
    --teal:       #4ECDC4;
    --teal2:      #3BADA5;
    --green:      #7BC8A4;
    --slate:      #8A9BB0;
    --slate2:     #5A6B80;
    --red:        #C85A5A;
    --border:     rgba(200,184,154,0.12);
    --border2:    rgba(78,205,196,0.2);
    --glass:      rgba(13,21,32,0.7);
    --glow:       0 0 20px rgba(78,205,196,0.08);
}

/* ── Global Reset ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp {
    background-color: var(--navy) !important;
    color: var(--ivory) !important;
    font-family: 'Rajdhani', sans-serif !important;
}

.stApp > .main { padding: 0 !important; }

/* ── Background Pattern ── */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(circle at 20% 50%, rgba(78,205,196,0.025) 0%, transparent 50%),
        radial-gradient(circle at 80% 20%, rgba(232,160,69,0.025) 0%, transparent 50%),
        linear-gradient(0deg, rgba(255,255,255,0.012) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.012) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 60px 60px, 60px 60px;
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1018 0%, #0D1520 100%) !important;
    border-right: 1px solid var(--border) !important;
    width: 300px !important;
}

section[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }

/* ── Headers ── */
h1, h2, h3 {
    font-family: 'Cinzel', Georgia, serif !important;
    letter-spacing: 0.04em !important;
}

h1 { color: var(--ivory) !important; font-size: 1.5rem !important; }
h2 { color: var(--sandstone) !important; font-size: 1.1rem !important; }
h3 { color: var(--teal) !important; font-size: 0.95rem !important; }

/* ── Sidebar logo / title ── */
.drishti-logo {
    padding: 20px 16px 16px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 12px;
}

.drishti-logo .title {
    font-family: 'Cinzel', serif;
    font-size: 1.35rem;
    color: var(--ivory);
    letter-spacing: 0.08em;
    line-height: 1.2;
}

.drishti-logo .subtitle {
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.7rem;
    color: var(--slate);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 2px;
}

.drishti-logo .devanagari {
    font-size: 0.85rem;
    color: var(--saffron);
    opacity: 0.7;
    margin-top: 4px;
}

/* ── Status dot ── */
.status-live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.7rem;
    font-family: 'Rajdhani', sans-serif;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    background: rgba(200,90,90,0.12);
    border: 1px solid rgba(200,90,90,0.3);
    color: #E88080;
}
.status-live::before { content: '●'; animation: blink 1.2s ease-in-out infinite; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }

.status-idle {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
    background: rgba(90,107,128,0.12);
    border: 1px solid rgba(90,107,128,0.3);
    color: var(--slate);
}
.status-idle::before { content: '●'; }

/* ── Metric Cards ── */
.metric-card {
    background: linear-gradient(135deg, rgba(28,42,62,0.9) 0%, rgba(20,30,48,0.95) 100%);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: border-color 0.3s ease;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent-color, var(--teal)), transparent);
}

.metric-card:hover { border-color: rgba(200,184,154,0.25); }

.metric-value {
    font-family: 'Source Code Pro', monospace;
    font-size: 2rem;
    font-weight: 500;
    line-height: 1;
    color: var(--accent-color, var(--teal));
}

.metric-label {
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--slate);
    margin-top: 5px;
}

.metric-delta {
    font-size: 0.7rem;
    color: var(--green);
    margin-top: 2px;
}

/* ── Panel containers ── */
.panel {
    background: rgba(20,30,48,0.6);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    backdrop-filter: blur(8px);
}

.panel-title {
    font-family: 'Cinzel', serif;
    font-size: 0.8rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--sandstone);
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Event feed ── */
.event-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 8px 10px;
    border-radius: 6px;
    margin-bottom: 6px;
    font-size: 0.8rem;
    animation: slideIn 0.3s ease;
}

.event-WARNING { background: rgba(232,160,69,0.08); border-left: 2px solid var(--saffron); }
.event-INFO    { background: rgba(78,205,196,0.06); border-left: 2px solid var(--teal); }
.event-ERROR   { background: rgba(200,90,90,0.08); border-left: 2px solid var(--red); }

@keyframes slideIn { from { opacity:0; transform: translateX(-8px); } to { opacity:1; transform: translateX(0); } }

.event-time { color: var(--slate2); font-size: 0.7rem; font-family: 'Source Code Pro', monospace; }
.event-msg  { color: var(--ivory); line-height: 1.3; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--navy3) 0%, var(--charcoal) 100%) !important;
    border: 1px solid var(--border2) !important;
    color: var(--ivory) !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.08em !important;
    border-radius: 6px !important;
    padding: 6px 16px !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    border-color: var(--teal) !important;
    color: var(--teal) !important;
    box-shadow: 0 0 12px rgba(78,205,196,0.15) !important;
}

/* ── Sliders & selects ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: var(--navy3) !important;
    border-color: var(--border) !important;
    color: var(--ivory) !important;
}

.stSlider > div > div > div {
    background: var(--teal) !important;
}

/* ── Video panel ── */
.video-panel {
    background: #050A10;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    position: relative;
}

.video-panel .scan-line {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--teal), transparent);
    animation: scan 3s linear infinite;
    opacity: 0.4;
}

@keyframes scan {
    from { transform: translateY(0); }
    to   { transform: translateY(540px); }
}

/* ── Progress bars ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--teal), var(--saffron)) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--navy2) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--slate) !important;
    font-family: 'Rajdhani', sans-serif !important;
    letter-spacing: 0.1em !important;
    padding: 10px 20px !important;
    border-bottom: 2px solid transparent !important;
}

.stTabs [aria-selected="true"] {
    color: var(--teal) !important;
    border-bottom: 2px solid var(--teal) !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: var(--navy3) !important;
    border: 1px solid var(--border) !important;
    color: var(--sandstone) !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.06em !important;
}

/* ── Dividers ── */
hr { border-color: var(--border) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--navy); }
::-webkit-scrollbar-thumb { background: var(--charcoal); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--slate2); }

/* ── Image display ── */
.stImage img {
    border-radius: 8px;
    width: 100%;
}

/* ── Upload ── */
.stFileUploader {
    background: var(--navy3) !important;
    border: 1px dashed var(--border2) !important;
    border-radius: 8px !important;
}

/* ── Top bar ── */
.top-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 20px;
    background: linear-gradient(90deg, rgba(13,21,32,0.95), rgba(20,30,48,0.9));
    border-bottom: 1px solid var(--border);
    margin-bottom: 0;
}

.top-bar-brand {
    font-family: 'Cinzel', serif;
    font-size: 1.1rem;
    color: var(--ivory);
    letter-spacing: 0.1em;
}

.top-bar-brand span { color: var(--saffron); }

/* ── Class tag ── */
.class-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    margin: 2px;
    font-family: 'Rajdhani', sans-serif;
}

/* ── Section decorative line ── */
.section-line {
    height: 1px;
    background: linear-gradient(90deg, var(--teal), var(--saffron), transparent);
    margin: 4px 0 16px;
    opacity: 0.4;
}

/* ── Sidebar section header ── */
.sidebar-section {
    font-family: 'Cinzel', serif;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--slate2);
    padding: 8px 0 4px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 8px;
}

/* ── Object class grid ── */
.class-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 4px;
    margin-top: 4px;
}

.class-item {
    background: rgba(78,205,196,0.06);
    border: 1px solid rgba(78,205,196,0.1);
    border-radius: 4px;
    padding: 4px 6px;
    font-size: 0.7rem;
    color: var(--slate);
    text-align: center;
    transition: all 0.2s;
}

.class-item:hover {
    background: rgba(78,205,196,0.12);
    color: var(--teal);
}

/* ── FPS gauge ── */
.fps-gauge {
    font-family: 'Source Code Pro', monospace;
    font-size: 2.5rem;
    font-weight: 500;
    color: var(--teal);
    text-align: center;
    line-height: 1;
}

/* ── Resource bar ── */
.resource-bar-container {
    margin-bottom: 10px;
}
.resource-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: var(--slate);
    margin-bottom: 3px;
}
.resource-bar {
    height: 4px;
    background: rgba(255,255,255,0.08);
    border-radius: 2px;
    overflow: hidden;
}
.resource-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.5s ease;
}

/* Tooltip / notification banner */
.alert-banner {
    padding: 10px 14px;
    border-radius: 8px;
    font-size: 0.82rem;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.alert-info { background: rgba(78,205,196,0.1); border: 1px solid rgba(78,205,196,0.2); color: var(--teal); }
.alert-warn { background: rgba(232,160,69,0.1); border: 1px solid rgba(232,160,69,0.2); color: var(--saffron); }
.alert-err  { background: rgba(200,90,90,0.1); border: 1px solid rgba(200,90,90,0.25); color: #E88080; }

/* Watermark */
.watermark {
    position: fixed;
    bottom: 16px;
    right: 20px;
    font-family: 'Cinzel', serif;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    color: rgba(200,184,154,0.2);
    pointer-events: none;
    z-index: 1000;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

def _init_state():
    defaults = {
        "engine":          DetectionEngine(),
        "tracker":         TrackerFactory.create("SORT"),
        "tracker_name":    "SORT",
        "video_source":    VideoSource(),
        "live_stats":      LiveStats(),
        "heatmap_gen":     HeatmapGenerator(),
        "event_detector":  EventDetector(),
        "resource_mon":    ResourceMonitor(),
        "tracking_stats":  TrackingStats(),
        "is_running":      False,
        "is_paused":       False,
        "frame_counter":   0,
        "class_counts":    defaultdict(int),
        "detection_log":   [],
        "tracking_history":[],
        "last_frame":      None,
        "last_annotated":  None,
        "last_fps":        0.0,
        "active_tracks":   [],
        "source_status":   "idle",
        "source_message":  "No source selected",
        "uploaded_file":   None,
        "session_events":  [],
        "conf_threshold":  0.45,
        "selected_model":  "YOLOv8 Nano (Fastest)",
        "selected_tracker":"SORT",
        "show_trajectories": True,
        "show_ids":        True,
        "show_conf":       True,
        "show_labels":     True,
        "target_classes":  [],
        "fps_limit":       25,
        "model_loaded":    False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()
S = st.session_state  # shorthand

# ══════════════════════════════════════════════════════════════════════════════
# PROCESSING LOOP
# ══════════════════════════════════════════════════════════════════════════════

_prev_time = time.perf_counter()

def process_one_frame() -> bool:
    """
    Read one frame, run detection + tracking, update stats.
    Returns True if a frame was successfully processed.
    """
    global _prev_time

    if not S.is_running or S.is_paused:
        return False

    ok, frame = S.video_source.read_frame()
    if not ok or frame is None:
        S.is_running = False
        S.source_status = "idle"
        S.source_message = "Stream ended or source unavailable"
        return False

    frame = resize_frame(frame, max_width=960)

    # Ensure model is loaded
    if not S.engine.is_loaded or not S.model_loaded:
        S.engine.load_model(S.selected_model)
        S.model_loaded = True

    # Detection
    detections = S.engine.detect(
        frame,
        confidence_threshold=S.conf_threshold,
        target_classes=S.target_classes if S.target_classes else None,
    )

    # Tracking
    S.active_tracks = S.tracker.update(detections)

    # Update class counts
    for d in detections:
        S.class_counts[d.class_name] += 1

    # Map track IDs back to detections for display
    track_map = {t.track_id: t for t in S.active_tracks}
    display_tracks = S.active_tracks  # draw from track objects

    # Render
    annotated = draw_annotations(
        frame,
        display_tracks,
        show_trajectories=S.show_trajectories,
        show_ids=S.show_ids,
        show_conf=S.show_conf,
        show_labels=S.show_labels,
    )

    # FPS
    now = time.perf_counter()
    dt = now - _prev_time
    fps = 1.0 / dt if dt > 0 else 0.0
    _prev_time = now

    annotated = draw_hud(annotated, fps, len(S.active_tracks),
                         S.selected_model, S.selected_tracker)

    # Store
    S.last_frame = frame
    S.last_annotated = annotated
    S.last_fps = fps
    S.frame_counter += 1

    # Analytics
    S.live_stats.record_frame(fps, detections, S.engine.get_avg_inference_time())
    S.heatmap_gen.update(S.active_tracks)
    S.tracking_stats.update(S.active_tracks, frame.shape)

    # Events (check every 30 frames)
    if S.frame_counter % 30 == 0:
        new_evts = S.event_detector.check_events(S.active_tracks, frame.shape)
        S.session_events.extend(new_evts)

    # Log detection (sampled, every 5 frames)
    if S.frame_counter % 5 == 0:
        for d in detections:
            S.detection_log.append({
                "timestamp": time.strftime("%H:%M:%S"),
                "frame": S.frame_counter,
                "class": d.class_name,
                "confidence": round(d.confidence, 3),
                "track_id": d.track_id,
                "x1": round(d.bbox[0]),
                "y1": round(d.bbox[1]),
                "x2": round(d.bbox[2]),
                "y2": round(d.bbox[3]),
            })
            if len(S.detection_log) > 2000:
                S.detection_log = S.detection_log[-2000:]

    return True


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # Logo / Brand
    st.markdown("""
    <div class="drishti-logo">
        <div class="title">Drishti<span style="color:#E8A045">AI</span></div>
        <div class="devanagari">दृष्टि — Vision Platform</div>
        <div class="subtitle">Enterprise Computer Vision</div>
    </div>
    """, unsafe_allow_html=True)

    # Status
    if S.is_running and not S.is_paused:
        st.markdown('<span class="status-live">Live</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-idle">Idle</span>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Video Source ──────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">▸ Video Source</div>', unsafe_allow_html=True)

    source_type = st.selectbox(
        "Source Type",
        ["Demo Mode", "Webcam", "Video File", "IP Camera / RTSP"],
        key="source_type_select",
        label_visibility="collapsed",
    )

    if source_type == "Demo Mode":
        if st.button("▶  Start Demo", use_container_width=True):
            ok, msg = S.video_source.open_demo()
            if ok:
                S.is_running = True
                S.source_status = "live"
                S.source_message = msg
            else:
                st.error(msg)

    elif source_type == "Webcam":
        cam_id = st.number_input("Camera ID", min_value=0, max_value=10, value=0)
        if st.button("▶  Open Webcam", use_container_width=True):
            ok, msg = S.video_source.open_webcam(int(cam_id))
            if ok:
                S.is_running = True
                S.source_status = "live"
                S.source_message = msg
            else:
                st.error(msg)

    elif source_type == "Video File":
        uploaded = st.file_uploader(
            "Upload Video",
            type=["mp4", "avi", "mov", "mkv"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            # Save to temp
            tmp_path = f"/tmp/{uploaded.name}"
            with open(tmp_path, "wb") as f:
                f.write(uploaded.read())
            S.uploaded_file = tmp_path
            st.success(f"Loaded: {uploaded.name}")

        if S.uploaded_file and st.button("▶  Process Video", use_container_width=True):
            ok, msg = S.video_source.open_file(S.uploaded_file)
            if ok:
                S.is_running = True
                S.source_status = "live"
                S.source_message = msg
            else:
                st.error(msg)

    elif source_type == "IP Camera / RTSP":
        stream_url = st.text_input(
            "Stream URL",
            placeholder="rtsp://192.168.1.100:554/stream",
            label_visibility="collapsed",
        )
        if stream_url and st.button("▶  Connect Stream", use_container_width=True):
            ok, msg = S.video_source.open_ip_camera(stream_url)
            if ok:
                S.is_running = True
                S.source_status = "live"
                S.source_message = msg
            else:
                st.error(msg)

    # Stream controls
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("⏸ Pause" if not S.is_paused else "▶ Resume",
                     use_container_width=True, disabled=not S.is_running):
            S.is_paused = not S.is_paused
    with col_b:
        if st.button("⏹ Stop", use_container_width=True, disabled=not S.is_running):
            S.is_running = False
            S.is_paused = False
            S.video_source.close()
            S.source_status = "idle"
            S.source_message = "Stream stopped"

    st.markdown("---")

    # ── Detection Model ───────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">▸ Detection Model</div>', unsafe_allow_html=True)

    model_choice = st.selectbox(
        "Model",
        list(DetectionEngine.SUPPORTED_MODELS.keys()),
        index=0,
        label_visibility="collapsed",
        key="model_choice_select",
    )
    if model_choice != S.selected_model:
        S.selected_model = model_choice
        S.model_loaded = False

    # ── Tracking ──────────────────────────────────────────────────────────────
    tracker_choice = st.selectbox(
        "Tracker",
        TrackerFactory.available(),
        index=0,
        label_visibility="collapsed",
        key="tracker_choice_select",
    )
    if tracker_choice != S.selected_tracker:
        S.selected_tracker = tracker_choice
        S.tracker = TrackerFactory.create(tracker_choice)
        S.tracker_name = tracker_choice

    st.markdown("---")

    # ── Parameters ────────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">▸ Parameters</div>', unsafe_allow_html=True)

    S.conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.1, max_value=0.95, value=0.45, step=0.05,
        help="Minimum detection confidence"
    )

    S.fps_limit = st.slider(
        "Max FPS",
        min_value=5, max_value=60, value=25, step=5,
    )

    st.markdown("---")

    # ── Class Filter ──────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">▸ Class Filter</div>', unsafe_allow_html=True)

    target_class_opts = ["person", "car", "truck", "bus", "motorcycle",
                         "bicycle", "dog", "cat", "traffic light", "bottle",
                         "chair", "laptop", "cell phone"]
    S.target_classes = st.multiselect(
        "Filter Classes",
        options=target_class_opts,
        default=[],
        label_visibility="collapsed",
        placeholder="All classes",
    )

    st.markdown("---")

    # ── Visualization ─────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">▸ Visualization</div>', unsafe_allow_html=True)

    S.show_trajectories = st.toggle("Show Trajectories", value=True)
    S.show_ids = st.toggle("Show Track IDs", value=True)
    S.show_conf = st.toggle("Show Confidence", value=True)
    S.show_labels = st.toggle("Show Labels", value=True)

    st.markdown("---")

    # ── Quick Stats ───────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">▸ Session Info</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.75rem; color:var(--slate); line-height:1.9; font-family:'Source Code Pro', monospace;">
        Frames : {S.frame_counter:,}<br>
        Duration : {S.live_stats.get_session_duration()}<br>
        Source : {S.video_source.source_info[:22]}<br>
        Resolution : {S.video_source.resolution}<br>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

# Top header bar
st.markdown(f"""
<div class="top-bar">
    <div class="top-bar-brand">Drishti<span>AI</span> — Real-Time Vision Platform</div>
    <div style="display:flex; gap:16px; align-items:center;">
        <span style="font-size:0.75rem; color:var(--slate);">
            Model: <span style="color:var(--sandstone)">{S.selected_model.split(" ")[0]}</span>
        </span>
        <span style="font-size:0.75rem; color:var(--slate);">
            Tracker: <span style="color:var(--sandstone)">{S.selected_tracker}</span>
        </span>
        <span style="font-size:0.75rem; color:var(--slate);">
            {time.strftime('%Y-%m-%d  %H:%M:%S')}
        </span>
    </div>
</div>
<div class="section-line"></div>
""", unsafe_allow_html=True)

# ── Process one frame ─────────────────────────────────────────────────────────
process_one_frame()

# ── Layout Tabs ──────────────────────────────────────────────────────────────
tab_live, tab_analytics, tab_heatmap, tab_events, tab_export = st.tabs([
    "👁  Live Feed",
    "📊  Analytics",
    "🌡  Heatmap",
    "⚠  Events",
    "📤  Export",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: LIVE FEED
# ══════════════════════════════════════════════════════════════════════════════

with tab_live:
    # ── Metric Row ─────────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)

    def metric_card(col, label, value, accent="#4ECDC4", delta=""):
        col.markdown(f"""
        <div class="metric-card" style="--accent-color:{accent}">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
            {"<div class='metric-delta'>" + delta + "</div>" if delta else ""}
        </div>
        """, unsafe_allow_html=True)

    metric_card(m1, "FPS", f"{S.last_fps:.0f}", "#4ECDC4")
    metric_card(m2, "Active Objects", str(len(S.active_tracks)), "#E8A045")
    metric_card(m3, "Unique Tracks", str(len(S.tracking_stats.total_unique_ids)), "#7BC8A4")
    metric_card(m4, "Avg Confidence",
                f"{S.live_stats.get_avg_confidence():.0%}" if S.live_stats.get_avg_confidence() > 0 else "—",
                "#C8B89A")
    metric_card(m5, "Total Frames", f"{S.frame_counter:,}", "#8A9BB0")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Video + Sidebar Panel ──────────────────────────────────────────────────
    vid_col, side_col = st.columns([3, 1], gap="medium")

    with vid_col:
        # Display frame
        if S.last_annotated is not None:
            try:
                import cv2
                frame_rgb = cv2.cvtColor(S.last_annotated, cv2.COLOR_BGR2RGB)
                st.image(frame_rgb, use_container_width=True, caption=None)
            except Exception:
                st.image(S.last_annotated, use_container_width=True)
        else:
            placeholder = create_placeholder_frame(960, 480, "Awaiting Source")
            try:
                import cv2
                ph_rgb = cv2.cvtColor(placeholder, cv2.COLOR_BGR2RGB)
                st.image(ph_rgb, use_container_width=True)
            except Exception:
                st.image(placeholder, use_container_width=True)

        # Video file progress
        if S.video_source.is_open and hasattr(S.video_source, 'get_progress'):
            progress = S.video_source.get_progress()
            if 0 < progress < 1:
                st.progress(progress, text=f"Video progress: {progress:.1%}")

    with side_col:
        # Detection list
        st.markdown('<div class="panel-title">🎯 Active Detections</div>', unsafe_allow_html=True)

        if S.active_tracks:
            # Group by class
            class_groups: dict = defaultdict(list)
            for t in S.active_tracks:
                class_groups[t.class_name].append(t)

            for cls, tracks in sorted(class_groups.items()):
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'align-items:center;padding:5px 8px;background:rgba(78,205,196,0.06);'
                    f'border-radius:5px;margin-bottom:4px;">'
                    f'<span style="font-size:0.8rem;color:#C8B89A;font-family:Rajdhani,sans-serif;">'
                    f'{cls}</span>'
                    f'<span style="font-size:0.75rem;color:#4ECDC4;font-family:\'Source Code Pro\',monospace;">'
                    f'{len(tracks)}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div style="color:var(--slate);font-size:0.8rem;text-align:center;'
                'padding:30px 0;">No active detections</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Class totals (session)
        st.markdown('<div class="panel-title">📈 Session Counts</div>', unsafe_allow_html=True)

        if S.class_counts:
            sorted_classes = sorted(S.class_counts.items(), key=lambda x: x[1], reverse=True)[:8]
            for cls, cnt in sorted_classes:
                pct = min(cnt / max(S.class_counts.values(), default=1) * 100, 100)
                st.markdown(f"""
                <div class="resource-bar-container">
                    <div class="resource-label">
                        <span>{cls}</span><span>{cnt:,}</span>
                    </div>
                    <div class="resource-bar">
                        <div class="resource-fill" style="width:{pct}%;background:linear-gradient(90deg,#4ECDC4,#E8A045)"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div style="color:var(--slate);font-size:0.8rem;text-align:center;'
                'padding:20px 0;">No data yet</div>',
                unsafe_allow_html=True,
            )

    # ── Auto-rerun while live ──────────────────────────────────────────────────
    if S.is_running and not S.is_paused:
        delay = max(0.02, 1.0 / S.fps_limit)
        time.sleep(delay)
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

with tab_analytics:
    # Resource monitor
    res = S.resource_mon.sample()

    ra, rb, rc = st.columns(3)
    with ra:
        st.markdown(f"""
        <div class="panel">
            <div class="panel-title">⚙ CPU Usage</div>
            <div class="fps-gauge" style="color:#E8A045">{res['cpu']:.0f}<span style="font-size:1rem">%</span></div>
            <div class="resource-bar" style="margin-top:10px">
                <div class="resource-fill" style="width:{res['cpu']}%;background:#E8A045"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with rb:
        st.markdown(f"""
        <div class="panel">
            <div class="panel-title">🧠 RAM Usage</div>
            <div class="fps-gauge" style="color:#7BC8A4">{res['ram']:.0f}<span style="font-size:1rem">%</span></div>
            <div class="resource-bar" style="margin-top:10px">
                <div class="resource-fill" style="width:{res['ram']}%;background:#7BC8A4"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with rc:
        st.markdown(f"""
        <div class="panel">
            <div class="panel-title">⚡ Inference Speed</div>
            <div class="fps-gauge">{S.engine.get_avg_inference_time():.0f}<span style="font-size:1rem">ms</span></div>
            <div style="font-size:0.72rem;color:var(--slate);text-align:center;margin-top:6px">
                per frame
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Charts row
    ch1, ch2 = st.columns(2)

    with ch1:
        fps_fig = S.live_stats.build_fps_chart()
        if fps_fig:
            st.plotly_chart(fps_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown(
                '<div class="panel" style="height:220px;display:flex;align-items:center;'
                'justify-content:center;color:var(--slate);font-size:0.85rem;">'
                'Start stream to see FPS chart</div>',
                unsafe_allow_html=True,
            )

    with ch2:
        obj_fig = S.live_stats.build_object_count_chart()
        if obj_fig:
            st.plotly_chart(obj_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown(
                '<div class="panel" style="height:220px;display:flex;align-items:center;'
                'justify-content:center;color:var(--slate);font-size:0.85rem;">'
                'Start stream to see object count chart</div>',
                unsafe_allow_html=True,
            )

    ch3, ch4 = st.columns(2)

    with ch3:
        dist_fig = S.live_stats.build_class_distribution_chart(dict(S.class_counts))
        if dist_fig:
            st.plotly_chart(dist_fig, use_container_width=True, config={"displayModeBar": False})

    with ch4:
        conf_fig = S.live_stats.build_confidence_chart()
        if conf_fig:
            st.plotly_chart(conf_fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("---")

    # Tracking Summary
    st.markdown("#### Tracking Summary")
    ts_c1, ts_c2, ts_c3, ts_c4 = st.columns(4)

    def small_metric(col, label, value):
        col.metric(label, value)

    small_metric(ts_c1, "Unique IDs Seen", str(len(S.tracking_stats.total_unique_ids)))
    small_metric(ts_c2, "Total Entries", str(sum(S.tracking_stats.class_entry_counts.values())))
    small_metric(ts_c3, "Peak Object Count", str(S.live_stats.peak_object_count))
    small_metric(ts_c4, "Peak FPS", f"{S.live_stats.peak_fps:.1f}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: HEATMAP
# ══════════════════════════════════════════════════════════════════════════════

with tab_heatmap:
    st.markdown("""
    <div class="alert-banner alert-info">
        ℹ  Heatmap accumulates movement density over the session.
        Red zones indicate high activity areas.
    </div>
    """, unsafe_allow_html=True)

    hm_fig = S.heatmap_gen.build_heatmap_chart()
    if hm_fig:
        st.plotly_chart(hm_fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown(
            '<div style="text-align:center;padding:60px;color:var(--slate);">'
            'Start detection to generate heatmap data</div>',
            unsafe_allow_html=True,
        )

    hm_col1, hm_col2 = st.columns(2)
    with hm_col1:
        if st.button("🔄  Reset Heatmap", use_container_width=True):
            S.heatmap_gen.reset()
            st.success("Heatmap cleared")

    with hm_col2:
        nonzero = int(np.count_nonzero(S.heatmap_gen._grid))
        st.markdown(f"""
        <div style="font-size:0.8rem;color:var(--slate);padding:8px;">
            Active grid cells: {nonzero}
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: EVENTS
# ══════════════════════════════════════════════════════════════════════════════

with tab_events:
    recent_events = S.event_detector.get_recent_events(20)

    if recent_events:
        for evt in recent_events:
            sev = evt.get("severity", "INFO")
            sev_class = f"event-{sev}"
            st.markdown(f"""
            <div class="event-item {sev_class}">
                <span style="font-size:1.1rem">{evt.get('icon','ℹ')}</span>
                <div>
                    <div class="event-msg">{evt.get('message','')}</div>
                    <div class="event-time">{evt.get('timestamp','')}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;color:var(--slate);">
            <div style="font-size:2rem;margin-bottom:12px;">🔍</div>
            <div>No events detected yet.</div>
            <div style="font-size:0.8rem;margin-top:6px;">
                Events are generated automatically during stream processing.
            </div>
        </div>
        """, unsafe_allow_html=True)

    if st.button("🧹 Clear Events"):
        S.event_detector.events.clear()
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5: EXPORT
# ══════════════════════════════════════════════════════════════════════════════

with tab_export:
    st.markdown("#### Export Detection & Tracking Data")

    exp_c1, exp_c2, exp_c3 = st.columns(3)

    with exp_c1:
        st.markdown('<div class="panel"><div class="panel-title">📄 Detection Log</div>', unsafe_allow_html=True)
        st.caption(f"{len(S.detection_log):,} records available")
        csv_data = export_detections_csv(S.detection_log)
        st.download_button(
            "⬇ Download Detection CSV",
            data=csv_data,
            file_name=f"drishti_detections_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with exp_c2:
        st.markdown('<div class="panel"><div class="panel-title">🎯 Tracking History</div>', unsafe_allow_html=True)
        st.caption(f"{len(S.tracking_stats.total_unique_ids):,} unique tracks")
        tracking_data = []
        for tid in S.tracking_stats.total_unique_ids:
            tracking_data.append({
                "track_id": tid,
                "class": "unknown",
                "entry_count": S.tracking_stats.class_entry_counts.get("person", 0),
            })
        trk_csv = export_tracking_log_csv(tracking_data)
        st.download_button(
            "⬇ Download Tracking CSV",
            data=trk_csv,
            file_name=f"drishti_tracking_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with exp_c3:
        st.markdown('<div class="panel"><div class="panel-title">📋 Session Report</div>', unsafe_allow_html=True)
        summary = build_session_summary(S.live_stats, S.tracking_stats, dict(S.class_counts))
        report_text = generate_text_report(summary, S.event_detector.get_recent_events(20))
        st.download_button(
            "⬇ Download Text Report",
            data=report_text.encode(),
            file_name=f"drishti_report_{time.strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Snapshot")

    snap_col1, snap_col2 = st.columns([2, 1])
    with snap_col1:
        if S.last_annotated is not None:
            try:
                import cv2
                snap_rgb = cv2.cvtColor(S.last_annotated, cv2.COLOR_BGR2RGB)
                st.image(snap_rgb, use_container_width=True, caption="Current frame")
            except Exception:
                st.image(S.last_annotated, use_container_width=True)

    with snap_col2:
        if S.last_annotated is not None:
            snap_bytes = frame_to_jpeg(S.last_annotated)
            st.download_button(
                "📸 Save Snapshot",
                data=snap_bytes,
                file_name=f"drishti_snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )

        if st.button("🔄 Reset Session", use_container_width=True):
            # Reset analytics
            S.live_stats = LiveStats()
            S.heatmap_gen = HeatmapGenerator()
            S.event_detector = EventDetector()
            S.tracking_stats = TrackingStats()
            S.class_counts = defaultdict(int)
            S.detection_log = []
            S.tracking_history = []
            S.frame_counter = 0
            S.tracker = TrackerFactory.create(S.selected_tracker)
            st.success("Session reset complete")
            st.rerun()

# ── Watermark ─────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="watermark">DrishtiAI Vision Platform — दृष्टि</div>',
    unsafe_allow_html=True,
)
