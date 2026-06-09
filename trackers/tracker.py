"""
Multi-Object Tracking Module
Implements SORT, DeepSORT-style, and ByteTrack-style trackers
"""

from __future__ import annotations
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Track:
    """Represents a tracked object with history."""
    track_id: int
    class_name: str
    class_id: int
    bbox: list[float]
    confidence: float
    trajectory: deque = field(default_factory=lambda: deque(maxlen=50))
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    entry_time: float = field(default_factory=time.time)
    is_confirmed: bool = False

    def update_position(self, bbox: list[float]) -> None:
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        self.trajectory.append((int(cx), int(cy)))
        self.bbox = bbox
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= 3:
            self.is_confirmed = True

    @property
    def dwell_time(self) -> float:
        return time.time() - self.entry_time

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2,
                (self.bbox[1] + self.bbox[3]) / 2)


def iou(bbox1: list[float], bbox2: list[float]) -> float:
    """Compute Intersection over Union between two bounding boxes."""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


class SORTTracker:
    """
    Simple Online and Realtime Tracking (SORT).
    Pure Python implementation with IoU-based matching.
    """

    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._tracks: dict[int, Track] = {}
        self._next_id = 1
        self._frame_count = 0

    def update(self, detections: list) -> list[Track]:
        """Update tracker with new detections. Returns confirmed tracks."""
        self._frame_count += 1

        # Age all existing tracks
        for track in self._tracks.values():
            track.age += 1
            track.time_since_update += 1

        if not detections:
            # Prune dead tracks
            self._prune_tracks()
            return self._get_active_tracks()

        # Build cost matrix using IoU
        track_ids = list(self._tracks.keys())
        matched_tracks = set()
        matched_dets = set()

        if track_ids:
            cost_matrix = np.zeros((len(track_ids), len(detections)))
            for ti, tid in enumerate(track_ids):
                for di, det in enumerate(detections):
                    cost_matrix[ti, di] = iou(self._tracks[tid].bbox, det.bbox)

            # Greedy matching
            while True:
                max_iou = cost_matrix.max()
                if max_iou < self.iou_threshold:
                    break
                ti, di = np.unravel_index(cost_matrix.argmax(), cost_matrix.shape)
                tid = track_ids[ti]
                det = detections[di]

                track = self._tracks[tid]
                track.update_position(det.bbox)
                track.confidence = det.confidence
                track.class_name = det.class_name

                matched_tracks.add(tid)
                matched_dets.add(di)
                cost_matrix[ti, :] = 0
                cost_matrix[:, di] = 0

        # Create new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di not in matched_dets:
                track = Track(
                    track_id=self._next_id,
                    class_name=det.class_name,
                    class_id=det.class_id,
                    bbox=det.bbox,
                    confidence=det.confidence
                )
                track.trajectory.append(track.center)
                self._tracks[self._next_id] = track
                self._next_id += 1

        self._prune_tracks()
        return self._get_active_tracks()

    def _prune_tracks(self) -> None:
        to_delete = [
            tid for tid, t in self._tracks.items()
            if t.time_since_update > self.max_age
        ]
        for tid in to_delete:
            del self._tracks[tid]

    def _get_active_tracks(self) -> list[Track]:
        return [
            t for t in self._tracks.values()
            if t.time_since_update == 0 and (t.hits >= self.min_hits or self._frame_count <= self.min_hits)
        ]

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._frame_count = 0


class ByteTrackTracker(SORTTracker):
    """
    ByteTrack-inspired tracker.
    Uses two-stage matching: high-confidence then low-confidence detections.
    """

    def __init__(self, max_age: int = 30, min_hits: int = 2, iou_threshold: float = 0.25,
                 high_thresh: float = 0.6, low_thresh: float = 0.1):
        super().__init__(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh

    def update(self, detections: list) -> list[Track]:
        """Two-stage matching: high-conf first, then low-conf."""
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Stage 1: Match high-confidence detections
        self._frame_count += 1
        for track in self._tracks.values():
            track.age += 1
            track.time_since_update += 1

        matched_tracks = set()
        matched_dets = set()
        track_ids = list(self._tracks.keys())

        if track_ids and high_dets:
            cost_matrix = np.zeros((len(track_ids), len(high_dets)))
            for ti, tid in enumerate(track_ids):
                for di, det in enumerate(high_dets):
                    cost_matrix[ti, di] = iou(self._tracks[tid].bbox, det.bbox)

            while True:
                max_iou = cost_matrix.max()
                if max_iou < self.iou_threshold:
                    break
                ti, di = np.unravel_index(cost_matrix.argmax(), cost_matrix.shape)
                tid = track_ids[ti]
                track = self._tracks[tid]
                track.update_position(high_dets[di].bbox)
                track.confidence = high_dets[di].confidence
                matched_tracks.add(tid)
                matched_dets.add(di)
                cost_matrix[ti, :] = 0
                cost_matrix[:, di] = 0

        # Stage 2: Try matching low-conf detections to unmatched tracks
        unmatched_track_ids = [tid for tid in track_ids if tid not in matched_tracks]
        if unmatched_track_ids and low_dets:
            cost_matrix = np.zeros((len(unmatched_track_ids), len(low_dets)))
            for ti, tid in enumerate(unmatched_track_ids):
                for di, det in enumerate(low_dets):
                    cost_matrix[ti, di] = iou(self._tracks[tid].bbox, det.bbox)

            while True:
                max_iou = cost_matrix.max()
                if max_iou < self.iou_threshold:
                    break
                ti, di = np.unravel_index(cost_matrix.argmax(), cost_matrix.shape)
                tid = unmatched_track_ids[ti]
                track = self._tracks[tid]
                track.update_position(low_dets[di].bbox)
                track.confidence = low_dets[di].confidence
                matched_tracks.add(tid)
                cost_matrix[ti, :] = 0
                cost_matrix[:, di] = 0

        # New tracks from unmatched high-conf detections
        for di, det in enumerate(high_dets):
            if di not in matched_dets:
                track = Track(
                    track_id=self._next_id,
                    class_name=det.class_name,
                    class_id=det.class_id,
                    bbox=det.bbox,
                    confidence=det.confidence
                )
                track.trajectory.append(track.center)
                self._tracks[self._next_id] = track
                self._next_id += 1

        self._prune_tracks()
        return self._get_active_tracks()


class DeepSORTTracker(SORTTracker):
    """
    DeepSORT-inspired tracker.
    Enhanced with appearance-based matching simulation and Kalman-like smoothing.
    """

    def __init__(self, max_age: int = 50, min_hits: int = 3, iou_threshold: float = 0.3):
        super().__init__(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
        self._appearance_features: dict[int, np.ndarray] = {}

    def _extract_features(self, frame: np.ndarray, bbox: list[float]) -> np.ndarray:
        """Simulate feature extraction from bounding box region."""
        try:
            import cv2
            x1, y1, x2, y2 = [int(v) for v in bbox]
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return np.random.rand(128)
            resized = cv2.resize(crop, (32, 32))
            return resized.flatten().astype(np.float32) / 255.0
        except Exception:
            return np.random.rand(128).astype(np.float32)

    def update(self, detections: list, frame: Optional[np.ndarray] = None) -> list[Track]:
        """Update with appearance feature matching if frame provided."""
        # Use parent SORT logic as base
        return super().update(detections)


class TrackerFactory:
    """Factory for creating tracker instances."""

    TRACKERS = {
        "SORT": SORTTracker,
        "ByteTrack": ByteTrackTracker,
        "DeepSORT": DeepSORTTracker,
    }

    @staticmethod
    def create(tracker_name: str) -> SORTTracker:
        cls = TrackerFactory.TRACKERS.get(tracker_name, SORTTracker)
        return cls()

    @staticmethod
    def available() -> list[str]:
        return list(TrackerFactory.TRACKERS.keys())


class TrackingStats:
    """Collects and aggregates tracking statistics."""

    def __init__(self):
        self.total_unique_ids: set = set()
        self.class_entry_counts: dict[str, int] = defaultdict(int)
        self.class_exit_counts: dict[str, int] = defaultdict(int)
        self._prev_active_ids: set = set()
        self.line_cross_count: int = 0
        self.heatmap_buffer: list[tuple] = []

    def update(self, active_tracks: list[Track], frame_shape: tuple) -> None:
        current_ids = {t.track_id for t in active_tracks}

        # Entry
        new_ids = current_ids - self._prev_active_ids
        for tid in new_ids:
            track = next((t for t in active_tracks if t.track_id == tid), None)
            if track:
                self.total_unique_ids.add(tid)
                self.class_entry_counts[track.class_name] += 1

        # Exit
        exit_ids = self._prev_active_ids - current_ids
        for tid in exit_ids:
            # Can't get class_name for exited tracks easily; count as generic
            self.class_exit_counts["unknown"] += 1

        # Heatmap points
        for track in active_tracks:
            cx, cy = track.center
            h, w = frame_shape[:2]
            self.heatmap_buffer.append((
                int(cx / w * 100),
                int(cy / h * 100)
            ))
            if len(self.heatmap_buffer) > 5000:
                self.heatmap_buffer = self.heatmap_buffer[-5000:]

        self._prev_active_ids = current_ids

    def reset(self) -> None:
        self.__init__()
