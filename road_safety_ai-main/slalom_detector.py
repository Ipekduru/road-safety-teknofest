from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional
import time

WINDOW_SECONDS = 3.0
MIN_DIRECTION_CHANGES = 3
MIN_LATERAL_PIXELS = 20
COOLDOWN_SECONDS = 2.0

@dataclass
class _TrackState:
    history: deque = field(default_factory=lambda: deque(maxlen=120))
    last_alert_time: float = 0.0
    last_direction: Optional[int] = None
    last_peak_x: Optional[float] = None

class SlalomDetector:
    def __init__(self, window_seconds=WINDOW_SECONDS, min_direction_changes=MIN_DIRECTION_CHANGES,
                 min_lateral_pixels=MIN_LATERAL_PIXELS, cooldown_seconds=COOLDOWN_SECONDS):
        self.window_seconds = window_seconds
        self.min_direction_changes = min_direction_changes
        self.min_lateral_pixels = min_lateral_pixels
        self.cooldown_seconds = cooldown_seconds
        self._tracks = defaultdict(_TrackState)

    def update(self, track_id, center_x, timestamp=None):
        if timestamp is None:
            timestamp = time.time()
        state = self._tracks[track_id]
        state.history.append((timestamp, center_x))
        if timestamp - state.last_alert_time < self.cooldown_seconds:
            return False
        return self._analyze(track_id, timestamp)

    def remove_track(self, track_id):
        self._tracks.pop(track_id, None)

    def get_direction_changes(self, track_id, timestamp=None):
        if timestamp is None:
            timestamp = time.time()
        return self._count_direction_changes(track_id, timestamp)

    def _analyze(self, track_id, now):
        changes = self._count_direction_changes(track_id, now)
        if changes >= self.min_direction_changes:
            self._tracks[track_id].last_alert_time = now
            return True
        return False

    def _count_direction_changes(self, track_id, now):
        state = self._tracks[track_id]
        cutoff = now - self.window_seconds
        window = [(t, x) for t, x in state.history if t >= cutoff]
        if len(window) < 4:
            return 0
        direction_changes = 0
        current_dir = None
        accumulated_dx = 0.0
        for i in range(1, len(window)):
            dx = window[i][1] - window[i-1][1]
            accumulated_dx += dx
            if abs(accumulated_dx) >= self.min_lateral_pixels:
                new_dir = 1 if accumulated_dx > 0 else -1
                if current_dir is not None and new_dir != current_dir:
                    direction_changes += 1
                current_dir = new_dir
                accumulated_dx = 0.0
        return direction_changes