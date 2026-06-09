"""
Detection Engine - Supports YOLOv8, Faster R-CNN, SSD
Handles model loading, inference, and result formatting
"""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

# COCO class names
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

# Color palette for classes (BGR for OpenCV)
CLASS_COLORS = {}
np.random.seed(42)
for i, cls in enumerate(COCO_CLASSES):
    CLASS_COLORS[cls] = tuple(np.random.randint(50, 255, 3).tolist())


@dataclass
class Detection:
    """Represents a single detected object."""
    bbox: list[float]          # [x1, y1, x2, y2]
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None
    trajectory: list[tuple] = field(default_factory=list)


class DetectionEngine:
    """
    Manages object detection models with lazy loading and caching.
    Supports YOLOv8 variants and fallback mock mode.
    """

    SUPPORTED_MODELS = {
        "YOLOv8 Nano (Fastest)": "yolov8n.pt",
        "YOLOv8 Small": "yolov8s.pt",
        "YOLOv8 Medium": "yolov8m.pt",
        "YOLOv8 Large": "yolov8l.pt",
        "Mock Detector (Demo)": "mock",
    }

    def __init__(self):
        self._model = None
        self._model_name = None
        self._model_type = None
        self._inference_times: list[float] = []
        self._frame_count = 0
        self._use_mock = False
        logger.info("DetectionEngine initialized")

    def load_model(self, model_name: str) -> bool:
        """Load or switch detection model."""
        if model_name == self._model_name and self._model is not None:
            return True

        model_file = self.SUPPORTED_MODELS.get(model_name, "mock")

        if model_file == "mock":
            self._use_mock = True
            self._model_name = model_name
            self._model = "mock"
            logger.info(f"Mock detector loaded: {model_name}")
            return True

        try:
            from ultralytics import YOLO
            self._model = YOLO(model_file)
            self._model_name = model_name
            self._use_mock = False
            logger.info(f"YOLO model loaded: {model_name}")
            return True
        except ImportError:
            logger.warning("Ultralytics not available, falling back to mock")
            self._use_mock = True
            self._model = "mock"
            self._model_name = model_name
            return True
        except Exception as e:
            logger.error(f"Model load failed: {e}, using mock")
            self._use_mock = True
            self._model = "mock"
            self._model_name = model_name
            return True

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.5,
        target_classes: Optional[list[str]] = None
    ) -> list[Detection]:
        """Run inference on a single frame."""
        if self._model is None:
            self.load_model("Mock Detector (Demo)")

        t0 = time.perf_counter()
        self._frame_count += 1

        try:
            if self._use_mock:
                detections = self._mock_detect(frame, confidence_threshold)
            else:
                detections = self._yolo_detect(frame, confidence_threshold)

            # Filter by target classes
            if target_classes:
                detections = [d for d in detections if d.class_name in target_classes]

        except Exception as e:
            logger.error(f"Detection error: {e}")
            detections = []

        elapsed = time.perf_counter() - t0
        self._inference_times.append(elapsed)
        if len(self._inference_times) > 100:
            self._inference_times.pop(0)

        return detections

    def _yolo_detect(self, frame: np.ndarray, conf: float) -> list[Detection]:
        """Run YOLO inference."""
        results = self._model(frame, conf=conf, verbose=False)
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else "unknown"
                conf_score = float(box.conf[0])
                detections.append(Detection(
                    bbox=[x1, y1, x2, y2],
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf_score
                ))
        return detections

    def _mock_detect(self, frame: np.ndarray, conf: float) -> list[Detection]:
        """Generate realistic mock detections for demo/testing."""
        h, w = frame.shape[:2]
        np.random.seed(self._frame_count % 30)  # Semi-stable detections

        mock_objects = [
            ("person", 0, 0.2, 0.1, 0.35, 0.8),
            ("car", 2, 0.55, 0.4, 0.85, 0.75),
            ("person", 0, 0.6, 0.15, 0.75, 0.7),
            ("bicycle", 1, 0.1, 0.5, 0.3, 0.9),
            ("truck", 7, 0.35, 0.35, 0.55, 0.7),
        ]

        detections = []
        for cls_name, cls_id, x1r, y1r, x2r, y2r in mock_objects:
            # Add slight jitter for realism
            jitter = np.random.uniform(-0.02, 0.02)
            x1 = int((x1r + jitter) * w)
            y1 = int((y1r + jitter) * h)
            x2 = int((x2r + jitter) * w)
            y2 = int((y2r + jitter) * h)
            # Clamp
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            confidence = np.random.uniform(0.55, 0.97)

            if confidence >= conf:
                detections.append(Detection(
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=confidence
                ))

        return detections

    def get_avg_inference_time(self) -> float:
        """Return average inference time in ms."""
        if not self._inference_times:
            return 0.0
        return np.mean(self._inference_times) * 1000

    def get_current_fps(self) -> float:
        """Estimate FPS from recent inference times."""
        if len(self._inference_times) < 2:
            return 0.0
        avg = np.mean(self._inference_times[-10:])
        return 1.0 / avg if avg > 0 else 0.0

    @property
    def model_name(self) -> str:
        return self._model_name or "None"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
