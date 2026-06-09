"""
Export Module
Generates CSV reports, PDF summaries, and annotated snapshots
"""

from __future__ import annotations
import io
import time
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


def export_detections_csv(detection_log: list[dict]) -> bytes:
    """Export detection log to CSV bytes."""
    try:
        import pandas as pd
        if not detection_log:
            df = pd.DataFrame(columns=["timestamp", "frame", "class", "confidence",
                                        "track_id", "x1", "y1", "x2", "y2"])
        else:
            df = pd.DataFrame(detection_log)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode()
    except ImportError:
        # Fallback: manual CSV
        lines = ["timestamp,frame,class,confidence,track_id,x1,y1,x2,y2"]
        for row in detection_log:
            lines.append(",".join(str(row.get(k, "")) for k in
                        ["timestamp", "frame", "class", "confidence",
                         "track_id", "x1", "y1", "x2", "y2"]))
        return "\n".join(lines).encode()


def export_summary_csv(stats: dict) -> bytes:
    """Export session summary statistics to CSV."""
    try:
        import pandas as pd
        rows = [{"metric": k, "value": v} for k, v in stats.items()]
        df = pd.DataFrame(rows)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode()
    except ImportError:
        lines = ["metric,value"]
        for k, v in stats.items():
            lines.append(f"{k},{v}")
        return "\n".join(lines).encode()


def export_tracking_log_csv(tracking_history: list[dict]) -> bytes:
    """Export full tracking history to CSV."""
    try:
        import pandas as pd
        if not tracking_history:
            return b"track_id,class,entry_time,dwell_time,trajectory_length\n"
        df = pd.DataFrame(tracking_history)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return buf.getvalue().encode()
    except ImportError:
        lines = ["track_id,class,entry_time,dwell_time,trajectory_length"]
        for row in tracking_history:
            lines.append(",".join(str(row.get(k, "")) for k in lines[0].split(",")))
        return "\n".join(lines).encode()


def snapshot_frame(frame: np.ndarray) -> Optional[bytes]:
    """Convert annotated frame to PNG bytes."""
    try:
        import cv2
        _, buf = cv2.imencode(".png", frame)
        return buf.tobytes()
    except Exception as e:
        logger.error(f"Snapshot error: {e}")
        return None


def build_session_summary(
    live_stats,
    tracking_stats,
    class_counts: dict,
) -> dict:
    """Build a structured session summary dict."""
    return {
        "session_duration": live_stats.get_session_duration(),
        "total_frames": live_stats.total_frames_processed,
        "avg_fps": f"{live_stats.get_current_fps():.1f}",
        "peak_fps": f"{live_stats.peak_fps:.1f}",
        "avg_confidence": f"{live_stats.get_avg_confidence():.3f}",
        "peak_object_count": live_stats.peak_object_count,
        "unique_tracks": len(tracking_stats.total_unique_ids),
        "total_entries": sum(tracking_stats.class_entry_counts.values()),
        **{f"count_{cls}": cnt for cls, cnt in class_counts.items()},
    }


def generate_text_report(summary: dict, events: list[dict]) -> str:
    """Generate a plain-text session report."""
    lines = [
        "=" * 60,
        "   DrishtiAI Vision Platform — Session Report",
        f"   Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "SESSION STATISTICS",
        "-" * 40,
    ]
    for k, v in summary.items():
        key_fmt = k.replace("_", " ").title()
        lines.append(f"  {key_fmt:<30} {v}")

    lines += [
        "",
        "RECENT EVENTS",
        "-" * 40,
    ]
    if events:
        for evt in events[:20]:
            lines.append(f"  [{evt.get('timestamp','?')}] {evt.get('icon','')} {evt.get('message','')}")
    else:
        lines.append("  No events recorded.")

    lines += ["", "=" * 60]
    return "\n".join(lines)
