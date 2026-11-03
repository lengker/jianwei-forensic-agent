"""Multi-object face tracking across video frames."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from services.core.logging import get_logger
from services.face.detector import Face
from services.face.landmark import iou

logger = get_logger(__name__)


class Track:
    """A single tracked face."""

    def __init__(self, face: Face, track_id: int) -> None:
        self.track_id = track_id
        self.box = np.array(face.box, dtype=np.float32)
        self.score = float(face.score)
        self.hits = 1
        self.age = 0
        self.history: List[np.ndarray] = [self.box.copy()]

    @property
    def area(self) -> int:
        return int(self.box[2] * self.box[3])

    def to_face(self) -> Face:
        return Face(
            x=int(self.box[0]),
            y=int(self.box[1]),
            w=int(self.box[2]),
            h=int(self.box[3]),
            score=self.score,
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "hits": self.hits,
            "age": self.age,
            "box": [round(float(v), 1) for v in self.box],
            "score": round(self.score, 4),
        }


class FaceTracker:
    """A simple IoU-based tracker (SORT-lite).

    It associates detections with existing tracks by IoU, applies a constant
    velocity model and drops tracks that have not been seen for a while.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 10,
        min_hits: int = 2,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: List[Track] = []
        self._next_id = 1

    # ------------------------------------------------------------------ #
    def update(self, detections: List[Face]) -> List[Face]:
        """Associate ``detections`` with the tracks and return the tracks."""
        if not self.tracks:
            for detection in detections:
                self._new_track(detection)
            return self._active_faces()

        # Predict each track forward with a constant velocity.
        for track in self.tracks:
            if len(track.history) >= 2:
                previous = track.history[-2]
                velocity = track.box - previous
                track.box = track.box + velocity
            track.age += 1

        matched: Dict[int, int] = {}
        unmatched_detections = list(range(len(detections)))

        for track_index, track in enumerate(self.tracks):
            best_detection = -1
            best_iou = self.iou_threshold
            for detection_index in unmatched_detections:
                detection = detections[detection_index]
                score = iou(track.to_face(), detection)
                if score >= best_iou:
                    best_iou = score
                    best_detection = detection_index
            if best_detection >= 0:
                matched[track_index] = best_detection
                unmatched_detections.remove(best_detection)

        for track_index, detection_index in matched.items():
            track = self.tracks[track_index]
            detection = detections[detection_index]
            # Exponential smoothing of the box.
            target = np.array(detection.box, dtype=np.float32)
            track.box = 0.6 * track.box + 0.4 * target
            track.score = 0.7 * track.score + 0.3 * detection.score
            track.hits += 1
            track.history.append(track.box.copy())

        for detection_index in unmatched_detections:
            self._new_track(detections[detection_index])

        # Retire stale tracks.
        self.tracks = [
            track
            for track in self.tracks
            if track.age - track.hits < self.max_age or track.hits >= self.min_hits
        ]

        return self._active_faces()

    # ------------------------------------------------------------------ #
    def _new_track(self, detection: Face) -> None:
        track = Track(detection, self._next_id)
        self._next_id += 1
        self.tracks.append(track)

    def _active_faces(self) -> List[Face]:
        return [track.to_face() for track in self.tracks if track.hits >= 1]

    @property
    def active_tracks(self) -> int:
        return len(self.tracks)

    def track_summary(self) -> List[Dict[str, Any]]:
        return [track.summary() for track in self.tracks]
