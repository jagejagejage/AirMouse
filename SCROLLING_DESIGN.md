# AirMouse scrolling audit and design

## Current pipeline audit (2026-11-02)

The webcam landmarks feed `two_finger_extension()`, which averages index and
middle tip-minus-PIP displacement along the wrist-to-middle-MCP axis, normalized
by palm length. `ScrollMotion` filters that scalar with a time-based 10 Hz
low-pass, locks a sign after 0.010 normalized reach, accumulates signed
fractional pixels at 2600 px per palm unit, and limits output to 1500 px/s and
48 pixels per frame.
`dispatch_scroll()` posts those signed integers as one-axis Quartz pixel units
to the HID event tap. It calls `pyautogui.failSafeCheck()` first; it does not
call `pyautogui.scroll()` and therefore does not incur PyAutoGUI's action pause.

The live failure came from two interacting gates. Scroll-mode entry required
both fingers extended, so the curl pose could leave the candidate path; while
mode was active, the loop rebased the signal as soon as that pose dropped,
discarding the curl before it reached the stroke recognizer. Also, the 0.018
start threshold was not merely a deadzone: the first threshold-crossing frame
was consumed, then the remaining travel was multiplied by only 850 px/unit.
At 30 FPS, the 900 px/s cap further limited each frame to 30 pixels. The
resulting combination commonly delivered only a handful of pixels per short
gesture. Quartz already used pixel units and signed values correctly; there was
no PyAutoGUI delay in that path.

Now matching extended or curled index/middle poses can enter scroll mode, and
the six-frame exit hysteresis lets the signal continue through a transient
pose mismatch. The recognizer remains direction-locked during return, so reset
motion cannot undo a stroke. The start threshold is subtracted from total
excursion rather than dropping the threshold-crossing frame. Output gain and
rate bound are raised; cumulative intended signed pixels, successfully posted
pixels, and per-frame cap clipping are shown separately in the overlay.

## Audit findings

- The old `ARMED → FLICK → RESET` recognizer intentionally emitted one fixed
  three tick burst for each threshold crossing. More motion while held was
  ignored, so a single short flick naturally looked like one wheel input.
- RESET waited for the smoothed reach to return within 0.032 of a fixed anchor.
  It did not update the anchor until rearming. Hand pose drift, one frame of
  jitter, or smoothing lag could leave it waiting; a direction change before
  neutral was consumed and never interpreted as the next stroke.
- The old motion value averaged 2D fingertip-to-PIP distances. Camera-plane
  rotation changed those distances' meaning, and frame-based smoothing depended
  on capture rate. Thresholds therefore represented different motion for
  different hand orientations and timing.
- Scroll entry required index and middle extension and both ring and pinky
  folding, despite neither folded finger contributing to motion. That created
  pose flicker and unnecessary entry failures.
- Scroll mode was stable for five frames, but scroll motion was rebased whenever
  the strict candidate dropped. Flicker could repeatedly erase its baseline.
- Dispatch called `pyautogui.scroll()` once per burst. That is a discrete,
  line-count API, not a smooth continuous trackpad signal; no output accumulator
  or rate bound existed. No timing or live webcam evidence can establish whether
  the previous one-call event was delivered consistently by every target app.
- The old automated tests modeled the state machine and mocked PyAutoGUI, but
  did not model palm rotation, frame-rate variation, or a continuous return
  phase. They did not establish live webcam performance.

## Design choice

Continuous finger extension/curl and velocity-only recognition both make
landmark jitter likely to produce unintended reverse events. A flick-and-reset
burst avoids drift but is abrupt and brittle. The replacement is a small hybrid
phase recognizer: ARMED establishes a neutral reach anchor; crossing a deliberate
motion threshold locks direction and emits bounded proportional pixel deltas;
a 0.022 reversal hysteresis enters RETURN, which emits nothing until three
consecutive frames place both raw and filtered reach near neutral with low
velocity. Crossing neutral while still moving cannot rearm. Direction changes
require reaching neutral. Frames over 180 ms apart rebase the signal and emit
nothing; reach jumps over 0.12
normalized palm units also rebase. Fractional accumulation is retained only
within a stroke and discarded at rearm, so rate limiting leaves no backlog.

The signal is the average index/middle tip-minus-PIP displacement projected onto
the wrist-to-middle-MCP palm axis and divided by palm length. This rejects global
translation, adapts to hand size, and is invariant to in-plane hand rotation.
Gesture entry now checks just the index and middle fingers using distances from
the wrist, allowing ring and pinky variation. The existing multi-frame mode
hysteresis remains to stabilize entry/exit and preserve click suppression.
Scroll-mode entry also requires the thumb/index gap to remain above the existing
pinch release distance. An already active scroll mode exits immediately once the
existing pinch freeze distance is crossed, allowing the unchanged pinch detector
and click dispatcher to handle that pinch.

On macOS, Quartz `CGEventCreateScrollWheelEvent` with pixel units is used instead
of PyAutoGUI's line-count `scroll`. Apple describes pixel units as producing
events most applications interpret as smooth scrolling, at about ten pixels per
line by default. `CGEventPost` posts one bounded event from the camera thread;
the app loop does not wait for a worker or schedule repeated burst calls. PyAutoGUI
remains responsible for cursor/click dispatch; the existing PyAutoGUI corner
fail-safe is explicitly checked before each native scroll post.

Sources: [Apple CGEventCreateScrollWheelEvent](https://developer.apple.com/documentation/coregraphics/cgeventcreatescrollwheelevent),
[Apple CGScrollEventUnit](https://developer.apple.com/documentation/coregraphics/cgscrolleventunit).
Quartz preserves the signed pixel value from AirMouse. macOS natural scrolling
can make the same signed event move page content in the opposite direction;
compare the overlay's locked direction and signed Quartz total separately from
the visible page movement when checking a live application.

## Live acceptance still required

Mocked tests establish the geometry and phase logic, not webcam tracking, Quartz
permission, event direction in every app, or comfort. Use the live sequence in
the project README and inspect the overlay signal, phase/direction, wheel pixel
delta, FPS, and tracking status if behavior is off.

## Sensitivity tuning

Start with `SCROLL_START_THRESHOLD=0.010`,
`SCROLL_REARM_THRESHOLD=0.014`, reversal hysteresis `0.022`,
`SCROLL_FILTER_CUTOFF=10.0`, `SCROLL_PIXELS_PER_PALM=2600.0`,
`SCROLL_MAX_PIXELS_PER_SECOND=1500.0`, and
`SCROLL_MAX_PIXELS_PER_FRAME=48`. Tune gain for page distance (higher
means more pixels for the same finger travel); tune the start threshold for
trigger effort (lower is easier but more sensitive to jitter); tune the rate
bound for burst smoothness (higher preserves faster motion). Keep the rearm
threshold above the start threshold so jitter near neutral does not repeatedly
rearm. The initial usability target is about 100–200 submitted pixels per
comfortable stroke. Validate the Quartz total in the overlay against actual
page movement in the target app.
