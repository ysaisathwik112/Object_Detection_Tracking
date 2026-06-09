# DrishtiAI Vision Platform
## दृष्टि — Enterprise Real-Time Object Detection & Multi-Object Tracking System

> *Drishti (दृष्टि)* means **Vision** or **Sight** in Sanskrit — an enterprise-grade AI computer vision platform built for smart cities, surveillance, traffic analytics, and industrial monitoring.

---

## Overview

DrishtiAI is a **production-ready, Python 3.13–compatible** computer vision platform providing:

- **Real-time object detection** using YOLOv8 / YOLOv11 (or any ONNX model)
- **Multi-object tracking** via SORT, ByteTrack, and DeepSORT
- **Live webcam & video file processing** with low-latency rendering
- **Interactive analytics dashboard** with Plotly charts
- **Activity heatmap generation**
- **Intelligent event detection** (crowd, traffic density, restricted zones)
- **One-click CSV / report export**
- **Indian-inspired enterprise dark UI** built with Streamlit

---

## Screenshots

```
┌─────────────────────────────────────────────────────────────────┐
│  DrishtiAI — Real-Time Vision Platform        2024-01-15 14:32  │
├────────────────┬────────────────────────────────────────────────┤
│  SIDEBAR       │  👁 Live Feed  │📊 Analytics│🌡 Heatmap│⚠Events│
│                │                                                 │
│  Source Type   │  [Live annotated video with bounding boxes]     │
│  Model Select  │                                                 │
│  Tracker       │  FPS:28 | Objects:5 | Tracks:12 | Conf:0.82   │
│  Confidence    │                                                 │
│  FPS Limit     │  Active Detections  │  Session Counts           │
│  Class Filter  │  person ──────── 3  │  person ████████ 1,240   │
│  Viz Toggles   │  car    ──────── 1  │  car    ████     320     │
│                │  truck  ──────── 1  │  truck  ██       180     │
└────────────────┴────────────────────────────────────────────────┘
```

---

## Architecture

```
Object_Detection_Tracking_System/
│
├── app.py                  # Main Streamlit application & UI
│
├── detection/
│   └── detector.py         # DetectionEngine (YOLO + mock)
│
├── trackers/
│   └── tracker.py          # SORT, ByteTrack, DeepSORT + TrackingStats
│
├── analytics/
│   └── analytics.py        # LiveStats, HeatmapGenerator, EventDetector
│
├── utils/
│   ├── renderer.py         # Frame annotation, HUD, bounding box drawing
│   ├── video_source.py     # Webcam, file, RTSP stream management
│   └── exporter.py         # CSV, report, snapshot export
│
├── models/                 # Auto-downloaded YOLO weights
├── exports/                # Exported files
├── reports/                # Generated reports
├── logs/                   # Application logs
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/drishti-ai
cd drishti-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Locally

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 3. Try Demo Mode

1. Open the app in browser
2. In sidebar, select **Demo Mode**
3. Click **▶ Start Demo**
4. The system runs with synthetic video — no camera needed

---

## Using Your Webcam

Change `requirements.txt` to use `opencv-python` instead of `opencv-python-headless`:

```bash
pip uninstall opencv-python-headless
pip install opencv-python
```

Then in the app:
1. Sidebar → **Webcam** → Camera ID `0`
2. Click **▶ Open Webcam**

---

## Using Video Files

1. Sidebar → **Video File**
2. Upload MP4/AVI/MOV/MKV
3. Click **▶ Process Video**

---

## Detection Models

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| YOLOv8 Nano | ⚡⚡⚡⚡ | ⭐⭐ | Edge devices, real-time |
| YOLOv8 Small | ⚡⚡⚡ | ⭐⭐⭐ | Balanced |
| YOLOv8 Medium | ⚡⚡ | ⭐⭐⭐⭐ | High accuracy |
| YOLOv8 Large | ⚡ | ⭐⭐⭐⭐⭐ | Maximum precision |
| Mock Detector | ⚡⚡⚡⚡⚡ | N/A | Demo/testing |

Models auto-download from Ultralytics on first use (~6–136MB).

---

## Tracking Algorithms

| Tracker | Speed | ID Stability | Best For |
|---------|-------|-------------|----------|
| SORT | Fast | Medium | Uncrowded scenes |
| ByteTrack | Fast | High | Crowded scenes, occlusion |
| DeepSORT | Medium | High | Long-term tracking |

---

## Deployment

### Streamlit Cloud

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → set `app.py` as entry point
4. Add `requirements.txt`

> **Note:** Webcam not available on Streamlit Cloud. Use Demo Mode or Video File upload.

### Hugging Face Spaces

```bash
# Create Space with Streamlit SDK
# Upload all files
# Set requirements.txt
```

### Docker

```dockerfile
FROM python:3.13-slim

WORKDIR /app
COPY . .

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t drishti-ai .
docker run -p 8501:8501 drishti-ai
```

### Render

1. Create new **Web Service** on Render
2. Connect GitHub repo
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`

---

## GPU Acceleration

Install CUDA-enabled PyTorch:

```bash
# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

YOLOv8 automatically uses GPU if available.

---

## Features Overview

### Live Detection
- Bounding boxes with corner accents
- Unique tracking IDs with persistent color-coded trajectories
- Confidence scores per detection
- HUD overlay (FPS, object count, model info, timestamp)
- Class-aware color palette

### Analytics Dashboard
- FPS trend chart
- Object count over time
- Class distribution bar chart
- Average confidence chart
- CPU / RAM resource gauges
- Inference latency monitor

### Heatmap
- Cumulative movement density visualization
- Teal → orange → red intensity scale
- Session-persistent accumulation
- One-click reset

### Event Detection
- 👥 Crowd detection (8+ persons threshold)
- 🚗 High traffic density (5+ vehicles)
- Severity levels: INFO / WARNING / ERROR
- Timestamped event feed

### Export
- Detection log CSV (frame-by-frame records)
- Tracking history CSV
- Session text report
- JPEG snapshot of current annotated frame

---

## Configuration

Adjust defaults in `app.py`:

```python
# Event thresholds
S.event_detector._crowd_threshold = 10  # persons

# Tracker parameters
tracker = SORTTracker(max_age=30, min_hits=3, iou_threshold=0.3)
tracker = ByteTrackTracker(high_thresh=0.6, low_thresh=0.1)
```

---

## Performance Tips

| Tip | Effect |
|-----|--------|
| Use YOLOv8 Nano | +60% FPS vs Medium |
| Lower confidence threshold | More detections, slightly slower |
| Limit FPS to 15–25 | Reduces CPU load |
| Disable trajectories | Slight rendering speedup |
| Use GPU | 3–10× faster inference |

---

## Industry Use Cases

- 🏙️ **Smart Cities** — traffic monitoring, crowd analytics
- 🏭 **Manufacturing** — PPE compliance, quality inspection
- 🛒 **Retail** — footfall analytics, zone dwell time
- 🏗️ **Construction** — safety monitoring
- 🔒 **Security** — intrusion detection, perimeter monitoring
- ✈️ **Airports / Stations** — crowd density, queue management
- 🚦 **Traffic** — vehicle counting, speed estimation

---

## License

MIT License — See [LICENSE](LICENSE)

---

## Credits

Built with:
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Streamlit](https://streamlit.io)
- [OpenCV](https://opencv.org)
- [Plotly](https://plotly.com)
- [PyTorch](https://pytorch.org)

---

*DrishtiAI — दृष्टि | See Everything. Know Everything.*
