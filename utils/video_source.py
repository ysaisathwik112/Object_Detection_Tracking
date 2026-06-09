"""
Video Source Manager
Handles webcam, video files, IP cameras, and RTSP streams
"""

from __future__ import annotations
import logging
import threading
import time
from enum import Enum
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class SourceType(Enum):
    WEBCAM = "webcam"
    VIDEO_FILE = "video_file"
    IP_CAMERA = "ip_camera"
    RTSP = "rtsp"
    DEMO = "demo"


class VideoSource:
    """
    Thread-safe video source manager.
    Supports webcam, video files, IP cameras, RTSP streams, and demo mode.
    """

    def __init__(self):
        self._cap = None
        self._source_type = SourceType.DEMO
        self._is_open = False
        self._lock = threading.Lock()
        self._last_frame: Optional[np.ndarray] = None
        self._frame_count = 0
        self._fps = 30.0
        self._width = 960
        self._height = 540
        self._source_info = "Demo"
        self._demo_generator = None

    def open_webcam(self, device_id: int = 0) -> tuple[bool, str]:
        """Open webcam by device ID."""
        self.close()
        if not HAS_CV2:
            return False, "OpenCV not available"
        try:
            cap = cv2.VideoCapture(device_id)
            if cap.isOpened():
                self._setup_cap(cap, SourceType.WEBCAM, f"Webcam #{device_id}")
                return True, f"Webcam {device_id} opened successfully"
            return False, f"Could not open webcam {device_id}"
        except Exception as e:
            logger.error(f"Webcam open error: {e}")
            return False, str(e)

    def open_file(self, file_path: str) -> tuple[bool, str]:
        """Open a video file."""
        self.close()
        if not HAS_CV2:
            return False, "OpenCV not available"
        try:
            cap = cv2.VideoCapture(file_path)
            if cap.isOpened():
                self._setup_cap(cap, SourceType.VIDEO_FILE, file_path.split("/")[-1])
                return True, f"Video file opened: {file_path}"
            return False, f"Cannot open video file: {file_path}"
        except Exception as e:
            logger.error(f"File open error: {e}")
            return False, str(e)

    def open_ip_camera(self, url: str) -> tuple[bool, str]:
        """Open IP camera or RTSP stream."""
        self.close()
        if not HAS_CV2:
            return False, "OpenCV not available"
        try:
            cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                src_type = SourceType.RTSP if "rtsp://" in url else SourceType.IP_CAMERA
                self._setup_cap(cap, src_type, url)
                return True, f"Stream opened: {url}"
            return False, f"Cannot connect to stream: {url}"
        except Exception as e:
            logger.error(f"IP cam error: {e}")
            return False, str(e)

    def open_demo(self) -> tuple[bool, str]:
        """Open synthetic demo source."""
        self.close()
        self._source_type = SourceType.DEMO
        self._is_open = True
        self._source_info = "Demo / Synthetic Feed"
        self._fps = 25.0
        self._width = 960
        self._height = 540
        self._demo_generator = self._synthetic_frame_generator()
        logger.info("Demo source opened")
        return True, "Demo mode active"

    def _setup_cap(self, cap, source_type: SourceType, info: str) -> None:
        with self._lock:
            self._cap = cap
            self._source_type = source_type
            self._source_info = info
            self._is_open = True
            self._fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            self._width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 960
            self._height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 540

    def read_frame(self) -> tuple[bool, Optional[np.ndarray]]:
        """Read the next frame."""
        if not self._is_open:
            return False, None

        with self._lock:
            try:
                if self._source_type == SourceType.DEMO:
                    frame = next(self._demo_generator, None)
                    if frame is None:
                        return False, None
                    self._frame_count += 1
                    self._last_frame = frame
                    return True, frame

                if self._cap is None or not self._cap.isOpened():
                    return False, None

                ret, frame = self._cap.read()
                if not ret:
                    # Loop video files
                    if self._source_type == SourceType.VIDEO_FILE:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = self._cap.read()
                    if not ret:
                        return False, None

                self._frame_count += 1
                self._last_frame = frame
                return True, frame

            except Exception as e:
                logger.error(f"Frame read error: {e}")
                return False, None

    def _synthetic_frame_generator(self):
        """Generate synthetic video frames for demo mode."""
        from utils.renderer import create_placeholder_frame
        t = 0
        while True:
            frame = create_placeholder_frame(self._width, self._height, "DEMO FEED")

            if HAS_CV2:
                # Animated scanning line
                y = int((t % self._height))
                cv2.line(frame, (0, y), (self._width, y), (78, 200, 196), 1)

                # Timestamp
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(frame, f"REC  {ts}", (20, self._height - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 80, 80), 1, cv2.LINE_AA)

            t += 8
            yield frame
            time.sleep(0.04)

    def close(self) -> None:
        """Release resources."""
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._is_open = False
            self._frame_count = 0
            self._demo_generator = None
        logger.info("Video source closed")

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def source_info(self) -> str:
        return self._source_info

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def resolution(self) -> str:
        return f"{self._width}×{self._height}"

    @property
    def source_type(self) -> SourceType:
        return self._source_type

    def get_total_frames(self) -> int:
        """For video files, return total frame count."""
        if self._cap and self._source_type == SourceType.VIDEO_FILE:
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return 0

    def get_progress(self) -> float:
        """Return playback progress 0-1 for video files."""
        total = self.get_total_frames()
        if total > 0:
            return self._frame_count / total
        return 0.0
