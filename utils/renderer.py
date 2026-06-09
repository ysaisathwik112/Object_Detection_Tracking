"""
Video Rendering Utilities
Handles annotation rendering, frame compositing, and snapshot export
"""

from __future__ import annotations
import logging
import time
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    logger.warning("OpenCV not available")

# ──────────────────────────────────────────────
# Visual constants
# ──────────────────────────────────────────────

PALETTE = {
    "person":     (78,  200, 196),   # Teal
    "car":        (232, 160,  69),   # Saffron
    "truck":      (200, 120,  60),   # Orange
    "bus":        (180,  90,  50),   # Dark orange
    "motorcycle": (140, 200, 160),   # Soft green
    "bicycle":    (100, 180, 220),   # Sky blue
    "dog":        (200, 160, 100),   # Sand
    "cat":        (180, 140, 200),   # Lavender
    "traffic light": (240, 200,  80), # Yellow
    "default":    (120, 140, 170),   # Slate
}

SEVERITY_COLORS = {
    "INFO":    (78, 200, 196),
    "WARNING": (232, 160, 69),
    "ERROR":   (200, 70, 70),
}


def get_class_color(class_name: str) -> tuple[int, int, int]:
    return PALETTE.get(class_name, PALETTE["default"])


def draw_annotations(
    frame: np.ndarray,
    tracks: list,
    show_trajectories: bool = True,
    show_ids: bool = True,
    show_conf: bool = True,
    show_labels: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, IDs, trajectories on frame."""
    if not HAS_CV2:
        return frame

    annotated = frame.copy()
    h, w = annotated.shape[:2]

    for track in tracks:
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        color = get_class_color(track.class_name)
        bgr = (color[2], color[1], color[0])  # RGB → BGR for OpenCV

        # Draw trajectory
        if show_trajectories and len(track.trajectory) > 1:
            pts = [(int(p[0]), int(p[1])) for p in track.trajectory]
            for i in range(1, len(pts)):
                alpha = max(0.15, i / len(pts))
                t_color = (int(bgr[0]*alpha), int(bgr[1]*alpha), int(bgr[2]*alpha))
                cv2.line(annotated, pts[i - 1], pts[i], t_color, 2, cv2.LINE_AA)
            # Trajectory dot
            if pts:
                cv2.circle(annotated, pts[-1], 4, bgr, -1, cv2.LINE_AA)

        # Bounding box with rounded corners simulation
        thickness = 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, thickness, cv2.LINE_AA)

        # Corner accents
        corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
        _draw_corner_accents(annotated, x1, y1, x2, y2, bgr, corner_len)

        # Label background + text
        if show_labels or show_ids or show_conf:
            label_parts = []
            if show_labels:
                label_parts.append(track.class_name)
            if show_ids and track.track_id is not None:
                label_parts.append(f"#{track.track_id}")
            if show_conf:
                label_parts.append(f"{track.confidence:.2f}")

            label = " ".join(label_parts)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness_txt = 1
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness_txt)

            # Label bg
            lx1, ly1 = x1, y1 - th - baseline - 6
            lx2, ly2 = x1 + tw + 8, y1

            if ly1 < 0:
                ly1 = y2
                ly2 = y2 + th + baseline + 6

            overlay = annotated.copy()
            cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), bgr, -1)
            cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)
            cv2.putText(annotated, label, (lx1 + 4, ly2 - baseline - 2),
                       font, font_scale, (255, 255, 255), thickness_txt, cv2.LINE_AA)

    return annotated


def _draw_corner_accents(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    color: tuple, length: int = 15
) -> None:
    """Draw corner accents on bounding box."""
    t = 3
    # Top-left
    cv2.line(frame, (x1, y1), (x1 + length, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + length), color, t, cv2.LINE_AA)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - length, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + length), color, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + length, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - length), color, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - length, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - length), color, t, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    fps: float,
    obj_count: int,
    model_name: str,
    tracker_name: str,
) -> np.ndarray:
    """Draw HUD overlay on top-left corner."""
    if not HAS_CV2:
        return frame

    overlay = frame.copy()
    h, w = frame.shape[:2]

    # Semi-transparent HUD background
    hud_w, hud_h = 260, 100
    cv2.rectangle(overlay, (8, 8), (8 + hud_w, 8 + hud_h), (15, 22, 38), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        (f"FPS: {fps:.1f}", (78, 200, 196), 0.55),
        (f"Objects: {obj_count}", (232, 160, 69), 0.55),
        (f"Model: {model_name.split(' ')[0]}", (180, 180, 180), 0.45),
        (f"Tracker: {tracker_name}", (180, 180, 180), 0.45),
    ]
    for i, (text, color, scale) in enumerate(lines):
        bgr = (color[2], color[1], color[0])
        cv2.putText(frame, text, (16, 32 + i * 20), font, scale, bgr, 1, cv2.LINE_AA)

    # Timestamp
    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, ts, (w - 90, 25), font, 0.5, (100, 120, 140), 1, cv2.LINE_AA)

    return frame


def draw_roi_zones(frame: np.ndarray, zones: list[dict]) -> np.ndarray:
    """Draw ROI zones on frame."""
    if not HAS_CV2 or not zones:
        return frame

    overlay = frame.copy()
    for zone in zones:
        pts = np.array(zone["points"], np.int32).reshape((-1, 1, 2))
        color = zone.get("color", (78, 200, 196))
        bgr = (color[2], color[1], color[0])
        cv2.polylines(overlay, [pts], True, bgr, 2, cv2.LINE_AA)
        cv2.fillPoly(overlay, [pts], (*bgr, 40))
        # Zone label
        cx = int(np.mean([p[0] for p in zone["points"]]))
        cy = int(np.mean([p[1] for p in zone["points"]]))
        cv2.putText(overlay, zone.get("name", "Zone"), (cx - 20, cy),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    return frame


def frame_to_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    """Encode frame to JPEG bytes."""
    if not HAS_CV2:
        return b""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def resize_frame(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Resize frame while preserving aspect ratio."""
    if not HAS_CV2:
        return frame
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def create_placeholder_frame(
    width: int = 960, height: int = 540, message: str = "No Signal"
) -> np.ndarray:
    """Create a stylized placeholder frame."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    if not HAS_CV2:
        return frame

    # Background gradient simulation
    for y in range(height):
        ratio = y / height
        r = int(12 + ratio * 8)
        g = int(18 + ratio * 10)
        b = int(32 + ratio * 15)
        frame[y, :] = [b, g, r]  # BGR

    # Grid lines
    grid_color = (28, 38, 55)
    for x in range(0, width, 60):
        cv2.line(frame, (x, 0), (x, height), grid_color, 1)
    for y in range(0, height, 60):
        cv2.line(frame, (0, y), (width, y), grid_color, 1)

    # Center circle
    cx, cy = width // 2, height // 2
    cv2.circle(frame, (cx, cy), 80, (30, 50, 70), 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 50, (40, 65, 90), 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 8, (78, 200, 196), -1, cv2.LINE_AA)

    # Crosshairs
    cv2.line(frame, (cx - 100, cy), (cx + 100, cy), (40, 60, 80), 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 100), (cx, cy + 100), (40, 60, 80), 1, cv2.LINE_AA)

    # Text
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(message, font, 0.9, 2)[0]
    tx = (width - text_size[0]) // 2
    cv2.putText(frame, message, (tx, cy + 120), font, 0.9, (78, 200, 196), 2, cv2.LINE_AA)
    cv2.putText(frame, "DrishtiAI Vision Platform", (cx - 130, cy + 150),
               font, 0.5, (100, 130, 160), 1, cv2.LINE_AA)

    return frame
