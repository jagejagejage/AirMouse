# AirMouse stable baseline and profiling report

## Baseline capture

The baseline was captured on 2026-11-03 in `backup-stable-baseline-20261103/` before diagnostic edits. It contains the application source, tests, dependency lists, README, scrolling design note, and the Python environment present at capture time. `git status` could not be inspected because this workspace has no `.git` directory; therefore there is no Git checkpoint or commit history to preserve. No files were overwritten to make the backup.

### Recorded operating settings

- Cursor: BALANCED One Euro stabilization enabled; min cutoff 2.2, beta 0.035, derivative cutoff 1.0; sensitivity 0.85; acceleration enabled; region size 0.50; precision mode off by default.
- Tracking: one hand maximum, video mode (`static_image_mode=False`), model complexity 0, detection confidence 0.6, tracking confidence 0.6. Camera index 0. Capture resolution and FPS are backend-selected; the program does not request a new resolution or FPS.
- Pinch: freeze at 0.55 hand sizes, click at 0.20, arm at 0.30, rearm at 0.60.
- Scrolling: enabled by default; threshold 0.010, rearm 0.014, reverse hysteresis 0.022, filter cutoff 10 Hz, gain 2600 px/palm unit, max 1500 px/s and 48 px/frame, three neutral frames to rearm, six frames to exit pose, 180 ms tracking gap.
- Cursor control starts OFF. Diagnostics D and calibration metrics C start OFF.

## Measurements

Press D to show the optional diagnostics. The camera line shows observed frame rate from successive frame-read completion times, the camera backend's reported FPS (often unknown or zero), actual frame dimensions, time spent in `read()`, interval standard deviation, and estimated missed intervals. The processing line shows MediaPipe `Hands.process()` time, cursor move dispatch call time, total frame-loop time, and the current raw-to-filtered landmark offset expressed in screen pixels. D is off by default; no sampling history is retained beyond a small 60-interval rolling window.

The filter offset describes the current position lag in pixels, not a fixed number of milliseconds. For a moving hand, compare that value with hand-processing and dispatch times: a small offset with high processing times points to computation or capture delay; a large offset while processing is quick points to intentional smoothing. The frame timer includes capture, image conversion, hand processing, gesture/mapping work, dispatch, and other loop work up to the measurement point. It does not include OpenCV window presentation and key polling. Dispatch timing measures the cursor movement API call only, not physical display response.

## Likely latency sources

1. Camera cadence and capture buffering: a slow or buffered camera read delays every observation. A mismatch between backend-reported FPS and observed frame rate, or large interval jitter/stale counts, is useful evidence.
2. MediaPipe inference: the current low-complexity single-hand configuration is already selected for modest compute, but inference remains the main per-frame CPU/GPU work and can dominate hand processing time.
3. Intentional One Euro smoothing: BALANCED filtering reduces jitter by trailing raw landmarks, especially at low movement speeds. The filter-offset readout makes this visible separately from inference and dispatch time.
4. Other synchronous loop work: landmark drawing, image conversion, accessibility target lookup, aim assist, and screen-position polling can add work. Some target lookup work is already separately shown in the existing overlay.
5. Cursor dispatch: PyAutoGUI move dispatch is synchronous, though it uses `_pause=False`; measure the reported call time before attributing lag to it.

## Safest optimization plan (ranked)

1. **Tune workload only after collecting a baseline.** If MediaPipe time consistently dominates, test one lower-workload model option or sampling interval change on a branch. Expected impact: high when inference is the bottleneck. Regression risk: medium because missed hand updates can affect smoothness and gestures. Test independently by changing one setting, keeping camera, filter and gesture values fixed, then compare D timing, pinch/scroll operation, and cursor traversal.
2. **Reduce avoidable synchronous per-frame work.** If hand processing is fast but frame time is high, profile and selectively skip/reduce nonessential overlay drawing or rate-limit non-gesture accessibility lookups while preserving gesture processing each frame. Expected impact: low to medium, depending on current target lookup activity. Risk: low for overlay-only work and medium for target lookup cadence. Test one change at a time with D/C off and on, verify cursor movement, target lock and pinch behavior, then compare frame time.
3. **Adjust camera capture behavior only if read cadence proves it is limiting.** First compare backend-reported FPS/resolution with observed cadence and jitter. A later experiment can request a supported camera mode or reduce buffering without changing MediaPipe or motion tuning. Expected impact: high if capture is buffered or slow; otherwise low. Risk: medium because camera backends differ and reduced resolution can harm landmark quality. Test one capture parameter per trial, compare observed cadence/read time, and run the full pinch, scroll and cursor checks.

Keep cursor smoothing, sensitivity, acceleration, resolution, MediaPipe settings, gestures, and background threading unchanged during the initial measurement pass. No performance optimization has been applied in this change.

## Rollback

To restore the exact pre-profiling project files, copy the corresponding files from `backup-stable-baseline-20261103/` over the root files. For example, from the project root:

```sh
cp backup-stable-baseline-20261103/airmouse.py .
cp backup-stable-baseline-20261103/aim_assist.py .
cp backup-stable-baseline-20261103/test_airmouse_logic.py .
cp backup-stable-baseline-20261103/test_aim_assist.py .
cp backup-stable-baseline-20261103/requirements.txt .
cp backup-stable-baseline-20261103/requirements-aim-assist.txt .
cp backup-stable-baseline-20261103/README.md .
cp backup-stable-baseline-20261103/SCROLLING_DESIGN.md .
```

Remove the added `diagnostics.py`, `test_diagnostics.py`, and `PROFILING_REPORT.md` if restoring the pre-profiling tree. No Git reset or checkout is available or needed. The backup copy remains intact.
