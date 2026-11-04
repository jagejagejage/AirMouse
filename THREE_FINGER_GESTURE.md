# Experimental three-finger Spaces gesture

## Behavior and settings

The feature starts OFF and toggles with **G** (also available from the OpenCV
window). It recognizes index, middle, and ring fingers extending toward the
camera. The classifier combines the 3D MCP/PIP/DIP/TIP chain direction and
straightness, relative negative-z advancement, palm-plane orientation, relaxed
pinky evidence, and thumb/index spacing. Its score is a geometry confidence,
not a MediaPipe probability. Default score threshold is 0.58, and four stable
frames are required to arm.

The palm center is the mean of MCP landmarks 5, 9, 13, and 17. Horizontal
displacement is measured against the armed center and divided by the 3D distance
between MCP landmarks 5 and 17. A swipe needs 0.75 palm widths and at least two
consistent horizontal increments. Vertical travel greater than 0.30 palm
widths, or 0.70 of horizontal travel, rejects the swipe. The detector dispatches
one action, then consumes all endpoint holding and return motion. Three stable
pose-release frames are required before another swipe can arm.

In `three_finger.py`, `CAMERA_MIRRORED = True` must match the existing
`cv2.flip(frame, 1)` before MediaPipe processing. With this default, positive
image x displacement maps to Control+Right Arrow and negative maps to
Control+Left Arrow. Set `INVERT_SPACE_DIRECTION = True` to reverse this mapping.
If camera preprocessing is changed, update `CAMERA_MIRRORED` to match; this
setting does not alter cursor mirroring itself.

## Isolation and safety

The feature does no classification while OFF. When ON, it starts suppressing
cursor and scroll output only after two consecutive high-scoring forward-pose
frames; the full swipe still requires four. The existing pinch detector is
called with its unchanged thresholds, confidence handling, state, freeze and
rearm behavior. A confirmed three-finger pose suppresses only that frame's
pinch dispatch, cursor move, or scroll emission; suppressed actions are not
queued. The pose classifier also rejects the existing pinch threshold and
maintains short pose-flicker grace. Disabling with G clears the pending pose and
swipe state immediately. The existing gesture ownership, scroll state machine,
Quartz dispatch, and mouse click dispatch implementations were not changed.

The system action is `Control+Left Arrow` or `Control+Right Arrow` using pynput
keyboard events. Enable the matching bindings at **System Settings > Keyboard >
Keyboard Shortcuts > Mission Control**. No private macOS APIs are used.

## Live positioning and validation

1. Start with G OFF and cursor control OFF. Confirm ordinary pinch, cursor, and
   scroll behavior first.
2. Enable the Mission Control left/right Space shortcuts in macOS settings.
3. Press G. With the palm angled edge-on, point index, middle, and ring
   fingertips straight toward the webcam. The fingers may appear short. Keep
   the thumb apart from the index; let the pinky fold or rest naturally.
4. Press D and wait for `forward pose YES` and `Swipe ARMED`. Move the MCP/palm
   center horizontally at least 0.75 palm widths. The preview is mirrored by
   default: preview-right means Control+Right. Keep vertical movement small.
5. Confirm exactly one Space action in the requested direction, hold at the end
   and return to the start, and verify no opposite action occurs. Release the
   three-finger pose for three frames, then repeat deliberately.
6. Check one-finger pointing, ordinary two-finger scrolling, and pinch clicking
   both with G off and after a pose release. Toggle G off during ARMING and
   during SWIPING to confirm that the pending action is cancelled.

The D rows expose ON/OFF, tracking status, forward pose score/reason, and
classifier gate metrics (core finger score, weakest finger, palm orientation,
pinky relaxation, thumb gap, and pinch gate). They also show normalized
horizontal displacement, recognized direction, IDLE/ARMING/ARMED/SWIPING/FIRED/
RESET state, and whether scroll was a candidate, active, or owned by the
three-finger gesture. Shortcut status distinguishes pending, sent, and failed
dispatches; a recognized swipe is no longer labeled as sent before pynput runs.

## Automated evidence and limitations

Tests use deterministic mocked normalized 3D landmarks with strong depth
foreshortening, plus upright-only, one-finger, two-finger, pinch, open-palm and
fist configurations. State tests mock keyboard events and never dispatch system
shortcuts. They cover direction, endpoint holds, return travel, rearming, loss,
flicker, jitter, vertical motion and disabling. This verifies the implemented
geometry and state logic only; MediaPipe's relative z values and hand visibility
in a real camera vary with lighting, angle and user anatomy. Reliable recognition
and ergonomic thresholds still require live webcam testing, which has not been
performed.

## Baseline backup and rollback

Before implementation, the complete source/test/configuration/documentation
baseline was copied to `backup-before-three-finger-20261103/`. Previous backup
directories were left intact. The workspace has no Git repository, so no Git
checkpoint is available.

From the project root, restore the pre-feature files with:

```sh
cp -p backup-before-three-finger-20261103/airmouse.py .
cp -p backup-before-three-finger-20261103/aim_assist.py .
cp -p backup-before-three-finger-20261103/diagnostics.py .
cp -p backup-before-three-finger-20261103/test_airmouse_logic.py .
cp -p backup-before-three-finger-20261103/test_aim_assist.py .
cp -p backup-before-three-finger-20261103/test_diagnostics.py .
cp -p backup-before-three-finger-20261103/requirements.txt .
cp -p backup-before-three-finger-20261103/requirements-aim-assist.txt .
cp -p backup-before-three-finger-20261103/README.md .
cp -p backup-before-three-finger-20261103/SCROLLING_DESIGN.md .
cp -p backup-before-three-finger-20261103/PROFILING_REPORT.md .
rm -f three_finger.py test_three_finger.py THREE_FINGER_GESTURE.md
```

This restores the exact pre-feature files and removes only the three newly added
feature files. Keep `backup-before-three-finger-20261103/` for recovery.
