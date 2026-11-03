import unittest

from diagnostics import PerformanceDiagnostics


class PerformanceDiagnosticsTests(unittest.TestCase):
    def test_read_timing_fps_jitter_and_stale_intervals(self):
        perf = PerformanceDiagnostics()
        perf.record_read(0.0, 0.010, requested_fps=30)
        perf.record_read(0.033, 0.034, requested_fps=30)
        perf.record_read(0.133, 0.134, requested_fps=30)
        self.assertAlmostEqual(perf.camera_read_ms, 1.0)
        self.assertAlmostEqual(perf.observed_fps, 1.0 / 0.062, delta=0.1)
        self.assertGreater(perf.interval_jitter_ms, 0)
        self.assertEqual(perf.dropped, 2)

    def test_processing_measurements_and_smoothing_offset(self):
        perf = PerformanceDiagnostics()
        perf.record(4.5, 0.7, 20.0)
        self.assertEqual((perf.hand_ms, perf.dispatch_ms, perf.frame_ms), (4.5, 0.7, 20.0))
        self.assertAlmostEqual(perf.smoothing_lag_px((0.5, 0.5), (0.4, 0.5), 101, 51), 10.0)
        self.assertEqual(perf.smoothing_lag_px(None, (0.4, 0.5), 101, 51), 0.0)


if __name__ == "__main__":
    unittest.main()
