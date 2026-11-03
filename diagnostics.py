"""Small rolling performance measurements used only by the D overlay."""
from collections import deque
import math


class PerformanceDiagnostics:
    def __init__(self, window=60):
        self.intervals = deque(maxlen=window)
        self.camera_read_ms = 0.0
        self.hand_ms = 0.0
        self.dispatch_ms = 0.0
        self.frame_ms = 0.0
        self.dropped = 0
        self._last_read_done = None
        self._expected_interval = None

    def record_read(self, started, done, requested_fps=0.0, observed_fps=0.0):
        self.camera_read_ms = max(0.0, (done - started) * 1000)
        if self._last_read_done is not None:
            interval = max(0.0, done - self._last_read_done)
            self.intervals.append(interval)
            fps = observed_fps or requested_fps
            if fps > 0:
                self._expected_interval = 1.0 / fps
                if interval > self._expected_interval * 1.5:
                    self.dropped += max(1, round(interval / self._expected_interval) - 1)
        self._last_read_done = done

    def record(self, hand_ms, dispatch_ms, frame_ms):
        self.hand_ms = max(0.0, hand_ms)
        self.dispatch_ms = max(0.0, dispatch_ms)
        self.frame_ms = max(0.0, frame_ms)

    @property
    def interval_jitter_ms(self):
        if len(self.intervals) < 2:
            return 0.0
        mean = sum(self.intervals) / len(self.intervals)
        return math.sqrt(sum((v - mean) ** 2 for v in self.intervals) / len(self.intervals)) * 1000

    @property
    def observed_fps(self):
        if not self.intervals:
            return 0.0
        mean = sum(self.intervals) / len(self.intervals)
        return 1.0 / mean if mean > 0 else 0.0

    def smoothing_lag_px(self, raw, filtered, width, height):
        """Current landmark filter offset in screen pixels (0 if not initialized)."""
        if raw is None or filtered is None:
            return 0.0
        return math.hypot((raw[0] - filtered[0]) * max(0, width - 1),
                          (raw[1] - filtered[1]) * max(0, height - 1))
