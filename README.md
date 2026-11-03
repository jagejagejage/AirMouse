# AirMouse

AirMouse uses a Mac's webcam and hand tracking to control the cursor with hand
motion and pinch gestures. Cursor control starts **off**. Enable it with F8 only
when ready to move the pointer; the PyAutoGUI corner fail-safe stays enabled.

## Setup

Requires macOS, Python 3.12, a webcam, and macOS Camera and Accessibility
permissions for the terminal or app running AirMouse.

```sh
cd ~/airmouse-local
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional native macOS Accessibility target discovery for aim assist:
python -m pip install -r requirements-aim-assist.txt
python airmouse.py
```

## Controls

| Key | Action |
| --- | --- |
| F8 | Toggle cursor control (off at startup) |
| V | Toggle two-finger scrolling (on by default) |
| G | Toggle experimental three-finger macOS Spaces switching (off by default) |
| M | Toggle magnetic aim assist (on by default) |
| L | Toggle experimental dwell target lock (off by default) |
| D / C | Show or hide diagnostics / calibration metrics |
| P | Cycle BALANCED, STABLE, RESPONSIVE stabilization |
| `\\` | Toggle precision mode |
| S / A | Toggle stabilization / acceleration |
| [ / ] | Shrink or grow movement calibration region |
| - / + | Lower or raise sensitivity |
| K | Send a diagnostic click at the cursor (control must be on) |
| Esc / Q | Exit |

## Working features

- Hand-tracked cursor movement with adjustable calibration, stabilization,
  sensitivity, acceleration, and precision.
- Thumb/index pinch clicking with guarded dispatch and a visible diagnostic
  overlay.
- Two-finger scrolling: with control enabled, hold index and middle fingers in
  a matching pose, then move them outward to scroll up or inward to scroll down.
  The neutral return motion is ignored.
- Optional magnetic aim assist and macOS Accessibility diagnostics.

## Experimental three-finger switching

G enables a three-finger forward pose followed by a horizontal swipe to switch
macOS Spaces. Configure the matching Control+Left/Right Arrow shortcuts in
System Settings > Keyboard > Keyboard Shortcuts > Mission Control. F8 is not
required for this gesture. Live webcam recognition is currently unreliable, so
this feature is experimental. See [THREE_FINGER_GESTURE.md](THREE_FINGER_GESTURE.md)
for gesture details and validation notes.

## Checks

```sh
python -m unittest discover -v
```
