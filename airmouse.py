"""Personal webcam air mouse. Cursor control starts disabled."""

import math
import threading
import ctypes
import time
import traceback

import cv2
import mediapipe as mp
import pyautogui
from pynput import keyboard
from aim_assist import AimAssist, TargetLock
from diagnostics import PerformanceDiagnostics
from three_finger import ThreeFingerFeature, dispatch_space_switch


# Cursor actions are opt-in each time the program starts.
CONTROL_ENABLED = threading.Event()
STOP_REQUESTED = threading.Event()
ASSIST_TOGGLE_REQUESTED = threading.Event()
DIAGNOSTIC_CLICK_REQUESTED = threading.Event()
PRECISION_TOGGLE_REQUESTED = threading.Event()
SCROLL_TOGGLE_REQUESTED = threading.Event()
THREE_FINGER_TOGGLE_REQUESTED = threading.Event()

# Keep PyAutoGUI's corner fail-safe enabled as a second way to abort control.
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

PINCH_FREEZE_THRESHOLD = 0.55
PINCH_CLICK_THRESHOLD = 0.20
# A clear, natural thumb/index opening used to arm at startup and rearm after
# a click. Keep it above the click threshold while allowing ordinary separation.
PINCH_OPEN_THRESHOLD = 0.30
PINCH_RELEASE_THRESHOLD = 0.60

JITTER_DEADZONE = 0.000001
DEFAULT_SENSITIVITY = 0.85
PRECISION_SCALE = 0.25
STABILIZATION_ENABLED = True
STABILIZATION_PRESETS = {
    "RESPONSIVE": {"min_cutoff": 2.5, "beta": 0.035, "derivative_cutoff": 1.0},
    "BALANCED": {"min_cutoff": 2.2, "beta": 0.035, "derivative_cutoff": 1.0},
    "STABLE": {"min_cutoff": 1.5, "beta": 0.035, "derivative_cutoff": 1.0},
}
DEFAULT_STABILIZATION_PRESET = "BALANCED"
FILTER_D_CUTOFF = 1.0
ACCELERATION_BASE_GAIN = 0.40
ACCELERATION_RANGE = 1.10
ACCELERATION_SPEED_SCALE = 0.45
FILTER_REANCHOR_GAP = 0.25
SCROLL_START_THRESHOLD = 0.010
SCROLL_REARM_THRESHOLD = 0.014
SCROLL_REVERSE_HYSTERESIS = 0.022
SCROLL_FILTER_CUTOFF = 10.0
SCROLL_PIXELS_PER_PALM = 2600.0
SCROLL_MAX_PIXELS_PER_SECOND = 1500.0
SCROLL_MAX_PIXELS_PER_FRAME = 48
SCROLL_MAX_CONTIGUOUS_DT = 0.060
SCROLL_TRACKING_GAP = 0.180
SCROLL_GESTURE_ENTER_FRAMES = 3
SCROLL_GESTURE_EXIT_FRAMES = 6


class OneEuroFilter:
    """Small adaptive low-pass filter for normalized landmark coordinates."""

    def __init__(self, min_cutoff=2.2, beta=0.035,
                 derivative_cutoff=FILTER_D_CUTOFF):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.reset()

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-3))

    def reset(self):
        self.value = None
        self.raw = None
        self.derivative = 0.0
        self.time = None

    def filter(self, value, now):
        if self.value is None or now is None or self.time is None:
            self.value, self.raw, self.time = value, value, now
            self.derivative = 0.0
            return value
        dt = max(1e-3, now - self.time)
        derivative = (value - self.raw) / dt
        da = self._alpha(self.derivative_cutoff, dt)
        self.derivative += da * (derivative - self.derivative)
        cutoff = self.min_cutoff + self.beta * abs(self.derivative)
        a = self._alpha(cutoff, dt)
        self.value += a * (value - self.value)
        self.raw, self.time = value, now
        return self.value


class CursorMotion:
    """Direct relative camera mapping with optional continuous acceleration."""

    def __init__(self, region_size=0.50, sensitivity=DEFAULT_SENSITIVITY,
                 acceleration_enabled=True, stabilization_enabled=STABILIZATION_ENABLED,
                 stabilization_preset=DEFAULT_STABILIZATION_PRESET):
        self.region_size = min(0.95, max(0.25, region_size))
        self.sensitivity = min(2.0, max(0.5, sensitivity))
        self.precision_enabled = False
        self.acceleration_enabled = bool(acceleration_enabled)
        self.stabilization_enabled = bool(stabilization_enabled)
        self.stabilization_preset = stabilization_preset if stabilization_preset in STABILIZATION_PRESETS else DEFAULT_STABILIZATION_PRESET
        self.filter_x = OneEuroFilter(**STABILIZATION_PRESETS[self.stabilization_preset])
        self.filter_y = OneEuroFilter(**STABILIZATION_PRESETS[self.stabilization_preset])
        self.reset()

    def reset(self):
        self.filter_x.reset()
        self.filter_y.reset()
        self.previous_raw = None
        self.position = None
        self.speed = 0.0
        self.remainder = (0.0, 0.0)
        self.filtered = None

    def rebase(self):
        """Forget velocity while retaining cursor position after a setting change."""
        self.previous_raw = None
        self.speed = 0.0
        self.remainder = (0.0, 0.0)
        self.filtered = None
        self.filter_x.reset()
        self.filter_y.reset()

    def adjust(self, setting, amount=0):
        if setting == "region":
            self.region_size = min(0.95, max(0.25, self.region_size + amount))
        elif setting == "sensitivity":
            self.sensitivity = min(2.0, max(0.5, self.sensitivity + amount))
        elif setting == "acceleration":
            self.acceleration_enabled = not self.acceleration_enabled
        elif setting == "stabilization":
            self.stabilization_enabled = not self.stabilization_enabled
        elif setting == "preset":
            presets = tuple(STABILIZATION_PRESETS)
            self.stabilization_preset = presets[(presets.index(self.stabilization_preset) + 1) % len(presets)]
            params = STABILIZATION_PRESETS[self.stabilization_preset]
            self.filter_x = OneEuroFilter(**params)
            self.filter_y = OneEuroFilter(**params)
        elif setting == "precision":
            self.precision_enabled = not self.precision_enabled
        self.rebase()

    def bounds(self):
        half = self.region_size / 2
        return (0.5 - half, 0.5 + half, 0.5 - half, 0.5 + half)

    def contains(self, x, y):
        """Whether a mirrored normalized hand point is inside the movement box."""
        left, right, top, bottom = self.bounds()
        return left <= x <= right and top <= y <= bottom

    def map(self, x, y, width, height, now=None):
        """Map normalized mirrored coordinates using direct relative deltas."""
        x_min, x_max, y_min, y_max = self.bounds()
        raw_x = min(1.0, max(0.0, (x - x_min) / (x_max - x_min)))
        raw_y = min(1.0, max(0.0, (y - y_min) / (y_max - y_min)))
        # A stale filter value after a frame/hand pause must never be replayed
        # as cursor motion. Anchor at the current observation and resume deltas
        # from the next frame.
        if (now is not None and self.previous_raw is not None and
                self.previous_raw[2] is not None and
                now - self.previous_raw[2] > FILTER_REANCHOR_GAP):
            self.filter_x.reset()
            self.filter_y.reset()
            self.previous_raw = None
        if self.stabilization_enabled:
            fx = self.filter_x.filter(raw_x, now)
            fy = self.filter_y.filter(raw_y, now)
        else:
            fx, fy = raw_x, raw_y
            self.filter_x.reset()
            self.filter_y.reset()
        self.filtered = (fx, fy)
        if self.position is None:
            self.position = (fx, fy)
            self.previous_raw = (fx, fy, now)
            return (round(fx * (width - 1)), round(fy * (height - 1)))
        if self.previous_raw is None:
            self.previous_raw = (fx, fy, now)
            return (round(self.position[0] * (width - 1)), round(self.position[1] * (height - 1)))

        px0, py0, prev_time = self.previous_raw
        dx, dy = fx - px0, fy - py0
        dt = max(0.001, now - prev_time) if now is not None and prev_time is not None else 1 / 30
        self.speed = math.hypot(dx, dy) / dt
        gain = ACCELERATION_BASE_GAIN
        if self.acceleration_enabled:
            gain += ACCELERATION_RANGE * self.speed / (self.speed + ACCELERATION_SPEED_SCALE)

        rx, ry = self.remainder
        dx, dy = dx + rx, dy + ry
        if abs(dx) < JITTER_DEADZONE:
            rx, dx = dx, 0.0
        else:
            rx = 0.0
        if abs(dy) < JITTER_DEADZONE:
            ry, dy = dy, 0.0
        else:
            ry = 0.0
        self.remainder = (rx, ry)
        px, py = self.position
        precision = PRECISION_SCALE if self.precision_enabled else 1.0
        out_x = px + dx * gain * self.sensitivity * precision
        out_y = py + dy * gain * self.sensitivity * precision
        self.previous_raw = (fx, fy, now)
        out_x = 0.0 if raw_x == 0 else 1.0 if raw_x == 1 else out_x
        out_y = 0.0 if raw_y == 0 else 1.0 if raw_y == 1 else out_y
        self.position = (min(1.0, max(0.0, out_x)), min(1.0, max(0.0, out_y)))
        return (round(self.position[0] * (width - 1)), round(self.position[1] * (height - 1)))


class PinchDetector:
    """Distance-only pinch detector with one click per open-close cycle."""

    MOVING, FROZEN, CLICKED, WAITING = "MOVING", "FROZEN", "CLICKED", "WAITING FOR OPEN"
    OPEN_DETECTED, READY = "OPEN DETECTED", "READY"

    def __init__(self, freeze_threshold=PINCH_FREEZE_THRESHOLD,
                 click_threshold=PINCH_CLICK_THRESHOLD,
                 release_threshold=PINCH_RELEASE_THRESHOLD,
                 open_threshold=PINCH_OPEN_THRESHOLD):
        if not click_threshold < freeze_threshold < release_threshold:
            raise ValueError("thresholds must satisfy click < freeze < release")
        if open_threshold <= click_threshold:
            raise ValueError("open threshold must exceed click threshold")
        self.freeze_threshold = freeze_threshold
        self.click_threshold = click_threshold
        self.release_threshold = release_threshold
        self.open_threshold = open_threshold
        self.state = self.WAITING
        self.last_rejection = self.WAITING
        self._ready_notice = False

    @property
    def locked(self):
        return self.state in (self.FROZEN, self.CLICKED)

    def update(self, separation, pointing=None, now=None, thumb=None, index=None,
               tracking_confidence=1.0):
        """Return (overlay state, click_now, freeze_cursor)."""
        if tracking_confidence < 0.5 or not math.isfinite(separation):
            self.state = self.WAITING
            self.last_rejection = self.WAITING
            self._ready_notice = False
            return self.WAITING, False, False
        if self.state == self.WAITING:
            if separation < self.open_threshold:
                return self.WAITING, False, False
            self.state = self.MOVING
            self._ready_notice = True
            return self.OPEN_DETECTED, False, False
        if self.state == self.MOVING:
            if self._ready_notice and separation > self.freeze_threshold:
                self._ready_notice = False
                return self.READY, False, False
            self._ready_notice = False
            if separation <= self.freeze_threshold:
                self.state = self.FROZEN
                if separation <= self.click_threshold:
                    self.state = self.CLICKED
                    return self.CLICKED, True, True
                return self.FROZEN, False, True
            return self.MOVING, False, False
        if self.state == self.FROZEN:
            if separation <= self.click_threshold:
                self.state = self.CLICKED
                return self.CLICKED, True, True
            if separation >= self.release_threshold:
                self.state = self.MOVING
                return self.READY, False, False
            return self.FROZEN, False, True
        if self.state == self.CLICKED:
            if separation >= self.release_threshold:
                self.state = self.MOVING
                return self.READY, False, False
            return self.CLICKED, False, True
        return self.WAITING, False, False


def is_two_finger_scroll(landmarks, thumb_index_separation=None):
    """Accept a matched index/middle pose; curling remains inside scroll mode."""
    if (thumb_index_separation is not None and
            thumb_index_separation <= PINCH_RELEASE_THRESHOLD):
        return False
    wrist = landmarks[0]
    extended = [distance(landmarks[tip], wrist) > distance(landmarks[pip], wrist) * 1.015
                for tip, pip in ((8, 6), (12, 10))]
    return extended[0] == extended[1]


class ScrollGesture:
    """Require consecutive frames to enter/leave scroll mode."""

    def __init__(self, enter_frames=SCROLL_GESTURE_ENTER_FRAMES,
                 exit_frames=SCROLL_GESTURE_EXIT_FRAMES):
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.active = False
        self._enter_count = 0
        self._exit_count = 0

    def update(self, candidate):
        if not self.active:
            self._enter_count = self._enter_count + 1 if candidate else 0
            if self._enter_count >= self.enter_frames:
                self.active = True
                self._enter_count = 0
                self._exit_count = 0
                return True
        else:
            self._exit_count = self._exit_count + 1 if not candidate else 0
            if self._exit_count >= self.exit_frames:
                self.active = False
                self._exit_count = 0
                self._enter_count = 0
                return True
        return False

    def reset(self):
        self.active = False
        self._enter_count = self._exit_count = 0

    def blocks_clicks(self, candidate=False):
        """Suppress pinch and diagnostic clicks while entering or scrolling."""
        return self.active or bool(candidate)


class ScrollMotion:
    """Directional stroke tracking: scroll outward, ignore the return stroke."""

    ARMED, STROKE, RETURN = "ARMED", "STROKE", "RETURN"

    def __init__(self, gain=SCROLL_PIXELS_PER_PALM,
                 start_threshold=SCROLL_START_THRESHOLD,
                 rearm_threshold=SCROLL_REARM_THRESHOLD, rearm_frames=3):
        self.gain = float(gain)
        self.start_threshold = max(0.004, float(start_threshold))
        self.rearm_threshold = max(0.003, float(rearm_threshold))
        self.rearm_frames = max(1, int(rearm_frames))
        self.reverse_hysteresis = max(self.rearm_threshold, SCROLL_REVERSE_HYSTERESIS)
        self.cutoff = SCROLL_FILTER_CUTOFF
        self.rebase()

    def rebase(self, extension=None):
        self.anchor = None if extension is None else float(extension)
        self.raw_extension = self.anchor
        self.smoothed_extension = self.anchor
        self.previous = self.anchor
        self.state = self.ARMED
        self.direction = 0
        self.peak = self.anchor
        self._rearm_count = 0
        self._last_raw_velocity = 0.0
        self._fractional_pixels = 0.0
        self.last_ticks = 0
        self.last_emitted = 0
        self.last_requested = 0.0
        self.last_clipped = 0.0
        self.last_time = None
        self.stroke_output = 0
        self.last_reversal_suppressed = False

    def update(self, extension, now=None):
        now = time.monotonic() if now is None else float(now)
        value = float(extension)
        self.last_ticks = self.last_emitted = 0
        self.last_requested = self.last_clipped = 0.0
        self.last_reversal_suppressed = False
        if not math.isfinite(value):
            return 0
        if self.raw_extension is not None and abs(value - self.raw_extension) > 0.12:
            # A single landmark jump is outside plausible finger reach motion.
            self.rebase(value)
            self.last_time = now
            return 0
        previous_raw = self.raw_extension
        self.raw_extension = value
        if self.smoothed_extension is None:
            self.rebase(value)
            self.last_time = now
            return 0
        raw_dt = max(0.0, now - self.last_time) if self.last_time is not None else 1 / 30
        if raw_dt > SCROLL_TRACKING_GAP:
            # A resumed tracker must establish a fresh baseline, never turn a
            # stale sample into a large wheel delta.
            self.rebase(value)
            self.last_time = now
            return 0
        dt = min(SCROLL_MAX_CONTIGUOUS_DT, raw_dt) if self.last_time is not None else 1 / 30
        raw_velocity = ((value - previous_raw) / dt
                        if dt > 0 and previous_raw is not None else 0.0)
        self._last_raw_velocity = raw_velocity
        alpha = 1.0 - math.exp(-2 * math.pi * self.cutoff * max(dt, 1 / 120))
        previous = self.smoothed_extension
        self.smoothed_extension += alpha * (value - self.smoothed_extension)
        current = self.smoothed_extension
        self.last_time = now
        if self.anchor is None:
            self.anchor = current
        delta = current - previous

        if self.state == self.ARMED:
            excursion = current - self.anchor
            if abs(excursion) < self.start_threshold:
                return 0
            self.direction = 1 if excursion > 0 else -1
            self.state = self.STROKE
            self.peak = current
            # Count stroke excursion beyond the start threshold, so crossing
            # the threshold does not discard the movement from that frame.
            delta = max(0.0, abs(current - self.anchor) - self.start_threshold)
        elif self.state == self.STROKE:
            if self.direction * (current - self.peak) < -self.reverse_hysteresis:
                self.state = self.RETURN
                self._rearm_count = 0
                self.last_reversal_suppressed = True
                return 0
            if self.direction * (current - self.peak) > 0:
                self.peak = current
            delta = max(0.0, self.direction * delta)
        else:
            # The return is consumed until both the measured and filtered
            # signals are settled near the original neutral point. Position
            # alone is insufficient: smoothing can cross neutral while raw
            # landmarks are still moving, which otherwise rearms mid-return.
            settled = (abs(current - self.anchor) <= self.rearm_threshold and
                       abs(value - self.anchor) <= self.rearm_threshold and
                       abs(raw_velocity) <= 0.50 and
                       abs(current - previous) / max(dt, 1 / 120) <= 0.50)
            if settled:
                self._rearm_count += 1
                if self._rearm_count >= self.rearm_frames:
                    self.state = self.ARMED
                    self.anchor = current
                    self.direction = 0
                    self._rearm_count = 0
                    self._fractional_pixels = 0.0
                    self.stroke_output = 0
            else:
                self._rearm_count = 0
            return 0

        if self.state != self.STROKE or delta <= 0:
            return 0
        elapsed = min(SCROLL_MAX_CONTIGUOUS_DT, dt or 1 / 30)
        pixels = delta * self.gain
        self.last_requested = self.direction * pixels
        allowed = min(SCROLL_MAX_PIXELS_PER_SECOND * elapsed,
                      SCROLL_MAX_PIXELS_PER_FRAME)
        pixels = min(pixels, allowed)
        self.last_clipped = self.direction * (self.last_requested - pixels)
        self._fractional_pixels += self.direction * pixels
        ticks = int(self._fractional_pixels)
        if ticks:
            self._fractional_pixels -= ticks
            self.last_ticks = self.last_emitted = ticks
            self.stroke_output += ticks
        return ticks

    def blocked_reason(self, now=None):
        if self.state == self.ARMED:
            return "ready" if self.anchor is not None else "waiting for baseline"
        if self.state == self.STROKE:
            return "scrolling up" if self.direction > 0 else "scrolling down"
        return "return to neutral; reverse suppressed"


def two_finger_extension(landmarks):
    """Palm-axis projected finger reach, normalized for hand scale/rotation."""
    wrist, middle_mcp = landmarks[0], landmarks[9]
    axis_x, axis_y = middle_mcp.x - wrist.x, middle_mcp.y - wrist.y
    norm = max(math.hypot(axis_x, axis_y), 1e-6)
    axis_x, axis_y = axis_x / norm, axis_y / norm
    palm_size = max(distance(wrist, middle_mcp), 1e-6)
    reaches = []
    for tip_id, pip_id in ((8, 6), (12, 10)):
        tip, pip = landmarks[tip_id], landmarks[pip_id]
        reaches.append(((tip.x - pip.x) * axis_x + (tip.y - pip.y) * axis_y) / palm_size)
    return sum(reaches) / len(reaches)


def post_quartz_scroll(amount, quartz):
    """Build and post a signed, one-axis pixel wheel event via Quartz."""
    event = quartz.CGEventCreateScrollWheelEvent(
        None, quartz.kCGScrollEventUnitPixel, 1, int(amount))
    if event is None:
        raise RuntimeError("Quartz could not create a scroll event")
    quartz.CGEventPost(quartz.kCGHIDEventTap, event)
    return amount


def dispatch_scroll(amount, backend=None):
    """Post one native pixel-wheel event; injected backends keep tests inert."""
    amount = int(amount)
    if not amount:
        return 0
    if backend is not None:
        backend.scroll(amount)
        return amount
    # Native Quartz posting bypasses PyAutoGUI, so preserve its corner abort.
    pyautogui.failSafeCheck()
    import Quartz
    return post_quartz_scroll(amount, Quartz)

def dispatch_click(click_point, mouse=pyautogui, before_down=None):
    """Move once, then send down/up at the actual fixed cursor position."""
    point = (int(click_point[0]), int(click_point[1]))
    mouse.moveTo(*point)
    actual = mouse.position()
    point = (int(actual.x), int(actual.y))
    if before_down is not None:
        before_down((int(click_point[0]), int(click_point[1])), point)
    try:
        mouse.mouseDown(button="left")
        return point
    finally:
        # No cursor movement is issued between down and up; always attempt release.
        mouse.mouseUp(button="left")


def move_cursor(point, mouse=pyautogui):
    """Move during normal tracking without PyAutoGUI's post-call pause."""
    mouse.moveTo(int(point[0]), int(point[1]), _pause=False)


def dispatch_controlled_click(control_enabled, click_point, mouse=pyautogui,
                              before_down=None):
    """Shared guarded dispatch used by gesture and keyboard diagnostics."""
    if not control_enabled:
        return None
    return dispatch_click(click_point, mouse=mouse, before_down=before_down)


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_index_pointing(landmarks):
    """Return whether index is extended while middle, ring, and pinky are folded."""
    wrist = landmarks[0]
    extended = []
    for tip_id, pip_id in ((8, 6), (12, 10), (16, 14), (20, 18)):
        tip_reach = distance(landmarks[tip_id], wrist)
        pip_reach = distance(landmarks[pip_id], wrist)
        extended.append(tip_reach > pip_reach * 1.08)
    return extended[0] and not any(extended[1:])


def accessibility_trusted():
    """Read macOS Accessibility trust state without requesting a permission change."""
    try:
        application_services = ctypes.CDLL(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        check_trust = application_services.AXIsProcessTrusted
        check_trust.restype = ctypes.c_bool
        return bool(check_trust())
    except (AttributeError, OSError):
        return None


def on_key_press(key):
    """Global keyboard controls, including optional Space-swiping gesture."""
    if key == keyboard.Key.esc:
        STOP_REQUESTED.set()
        return False
    if key == keyboard.Key.f8:
        if CONTROL_ENABLED.is_set():
            CONTROL_ENABLED.clear()
            print("AirMouse control OFF")
        else:
            CONTROL_ENABLED.set()
            print("AirMouse control ON")
    try:
        if key.char == "\\":
            PRECISION_TOGGLE_REQUESTED.set()
        if key.char and key.char.lower() == "v":
            SCROLL_TOGGLE_REQUESTED.set()
        if key.char and key.char.lower() == "g":
            THREE_FINGER_TOGGLE_REQUESTED.set()
        if key.char and key.char.lower() == "m":
            ASSIST_TOGGLE_REQUESTED.set()
        if key.char and key.char.lower() == "k" and CONTROL_ENABLED.is_set():
            DIAGNOSTIC_CLICK_REQUESTED.set()
    except AttributeError:
        pass


def main():
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    screen_width, screen_height = pyautogui.size()
    accessibility_ok = accessibility_trusted()
    if screen_width <= 0 or screen_height <= 0:
        raise RuntimeError(
            f"PyAutoGUI reported invalid screen size {screen_width}x{screen_height}; "
            "start AirMouse in an active macOS GUI session before enabling control."
        )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open the webcam. Check macOS Camera permissions and close other camera apps."
        )
    requested_camera_fps = camera.get(cv2.CAP_PROP_FPS)
    camera_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    camera_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    perf = PerformanceDiagnostics()

    motion = CursorMotion()
    last_cursor = (screen_width // 2, screen_height // 2)
    mouse_error = "None"
    click_dispatch = "IDLE"
    last_click_point = None
    last_actual_before_down = None
    last_issued = None
    intended_x = intended_y = None
    locked_x = locked_y = None
    pinch_detector = PinchDetector()
    scroll_gesture = ScrollGesture()
    scroll_motion = ScrollMotion()
    scroll_enabled = True
    three_finger_feature = ThreeFingerFeature()
    three_finger_enabled = three_finger_feature.enabled
    three_finger_swipe = three_finger_feature.swipe
    forward_pose = None
    three_finger_action = "none"
    three_finger_dispatch_status = "idle"
    three_finger_scroll_status = "not evaluated"
    aim_assist = AimAssist()
    target_lock = TargetLock(aim_assist)
    lock_overlay_state = "NO TARGET"
    debug_overlay = False
    calibration_mode = False
    camera_fps = 0.0
    frame_latency_ms = 0.0
    last_position_poll = 0.0
    cached_physical_position = None
    pinch_count = dispatch_count = 0
    last_scroll_ticks = 0
    scroll_intended_total = scroll_dispatched_total = 0
    scroll_last_reason = "waiting for gesture"
    current_gap = float("inf")
    minimum_gap = float("inf")
    click_threshold_crossed = False
    pinch_outcome_logged = False
    cursor_update_ms = 0.0
    last_calibration_index = last_calibration_cursor = None
    stationary_anchor = None
    stationary_drift_px = 0.0
    slow_motion_frames = fast_motion_frames = 0
    camera_read_ms = process_ms = 0.0
    dispatch_ms = 0.0

    listener = keyboard.Listener(on_press=on_key_press)
    listener.start()
    print("AirMouse started with cursor control OFF. F8 toggles control; K diagnostic click (when ON); Esc or Q exits.")
    print("V toggles two-finger scrolling; extend index+middle away from palm to scroll up, curl inward to scroll down.")
    print("G toggles experimental three-finger forward swipe Space switching (OFF at startup).")
    print("M toggles magnetic aim assist; L toggles optional target lock. P cycles stabilization presets.")
    print("D toggles debug overlay; C toggles calibration metrics; \\ toggles precision mode. Region [ / ], sensitivity - / +, A acceleration, S stabilization.")
    print(f"Detected screen size: {screen_width}x{screen_height}. PyAutoGUI fail-safe is enabled.")
    print(f"macOS Accessibility permission: {'granted' if accessibility_ok is True else 'not granted' if accessibility_ok is False else 'unknown'}")
    print("If movement reports a permission error, allow this Python/Terminal app in System Settings > Privacy & Security > Accessibility, then restart it.")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        ) as hands:
            while not STOP_REQUESTED.is_set():
                frame_started = time.perf_counter()
                ok, frame = camera.read()
                read_done = time.perf_counter()
                perf.record_read(frame_started, read_done, requested_camera_fps, camera_fps)
                camera_read_ms = perf.camera_read_ms
                camera_fps = perf.observed_fps
                if not ok:
                    print("Camera frame unavailable; stopping.")
                    break
                camera_height, camera_width = frame.shape[:2]

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hand_started = time.perf_counter()
                result = hands.process(rgb)
                detection_done = time.perf_counter()
                process_ms = (detection_done - hand_started) * 1000
                pointing = False
                scroll_candidate = False
                scroll_mode = False
                pinch_status = PinchDetector.WAITING
                freeze_cursor = False
                selected_target = None
                intended_x = intended_y = None
                click_reason = "waiting for gesture"
                key_diagnostic = DIAGNOSTIC_CLICK_REQUESTED.is_set()
                changed_mode = False
                scroll_ticks = 0
                separation = None
                finger_extension = 0.0

                if SCROLL_TOGGLE_REQUESTED.is_set():
                    SCROLL_TOGGLE_REQUESTED.clear()
                    scroll_enabled = not scroll_enabled
                    scroll_gesture.reset()
                    scroll_motion.rebase()
                    print(f"Two-finger scrolling {'ON' if scroll_enabled else 'OFF'}")

                if THREE_FINGER_TOGGLE_REQUESTED.is_set():
                    THREE_FINGER_TOGGLE_REQUESTED.clear()
                    three_finger_enabled = three_finger_feature.toggle()
                    forward_pose = three_finger_feature.pose
                    three_finger_dispatch_status = "idle"
                    print(f"Three-finger Space switching {'ON' if three_finger_enabled else 'OFF'}")

                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    landmarks = hand.landmark
                    pointing = is_index_pointing(landmarks)
                    hand_size = max(distance(landmarks[0], landmarks[9]), 1e-6)
                    separation = distance(landmarks[4], landmarks[8]) / hand_size
                    three_finger_action = three_finger_feature.update(
                        landmarks, thumb_index_separation=separation)
                    forward_pose = three_finger_feature.pose
                    if three_finger_action:
                        three_finger_dispatch_status = f"pending {three_finger_action}"
                        try:
                            dispatch_space_switch(three_finger_action, keyboard)
                            three_finger_dispatch_status = f"sent {three_finger_action}"
                            print(f"Space switch dispatched: {three_finger_action}")
                        except Exception as exc:
                            three_finger_dispatch_status = f"FAILED {type(exc).__name__}: {exc}"
                            three_finger_swipe.last_action = f"ERROR: {type(exc).__name__}"
                            print(f"Space switch dispatch failed: {type(exc).__name__}: {exc}")
                    three_finger_suppressed = (three_finger_enabled and
                                               three_finger_swipe.suppress_conflicting_actions)
                    # An approaching thumb/index pinch must win over scroll pose
                    # entry, and must end an already active scroll mode promptly.
                    scroll_candidate = is_two_finger_scroll(landmarks, separation)
                    if separation <= PINCH_FREEZE_THRESHOLD and scroll_gesture.active:
                        scroll_gesture.reset()
                    finger_extension = two_finger_extension(landmarks)
                    if not scroll_enabled or not CONTROL_ENABLED.is_set():
                        scroll_gesture.reset()
                        scroll_motion.rebase(finger_extension)
                        changed_mode = False
                    else:
                        changed_mode = scroll_gesture.update(scroll_candidate)
                    scroll_mode = (scroll_enabled and CONTROL_ENABLED.is_set() and
                                   scroll_gesture.active)
                    three_finger_scroll_status = (
                        f"candidate {'YES' if scroll_candidate else 'NO'}; "
                        f"mode {'ACTIVE' if scroll_mode else 'OFF'}; "
                        f"owner {'three-finger' if three_finger_suppressed else 'scroll' if scroll_mode else 'none'}")
                    if changed_mode:
                        scroll_motion.rebase(finger_extension)
                        motion.rebase()
                    was_locked = pinch_detector.locked
                    previous_pinch_state = pinch_detector.state
                    current_gap = separation
                    minimum_gap = min(minimum_gap, separation)
                    if separation <= pinch_detector.click_threshold:
                        click_threshold_crossed = True
                    now = time.monotonic()
                    # Hand landmark presence is optional in MediaPipe's video
                    # result and defaults to 0 when unset. Do not treat that
                    # protobuf default as tracking loss: a detected hand is
                    # already gated by Hands.process() and the landmarks here.
                    pinch_status, click_now, freeze_cursor = pinch_detector.update(separation)
                    # A pinch can still update its detector state in scroll mode,
                    # but can never dispatch a click or cursor movement there.
                    if scroll_enabled and scroll_gesture.blocks_clicks(scroll_candidate):
                        click_now = False
                    if click_now:
                        pinch_count += 1
                        pinch_outcome_logged = False
                        print(f"PINCH TRIGGERED: gap={separation:.3f}; dispatch pending")

                    if ASSIST_TOGGLE_REQUESTED.is_set():
                        ASSIST_TOGGLE_REQUESTED.clear()
                        print(f"Magnetic aim assist {'ON' if aim_assist.toggle() else 'OFF'}")

                    if CONTROL_ENABLED.is_set():
                        index_tip = landmarks[8]
                        if scroll_mode:
                            motion.rebase()
                            aim_assist.selected = None
                            if three_finger_suppressed:
                                scroll_motion.rebase(finger_extension)
                                three_finger_swipe.suppression_reason = "three-finger Space gesture owns motion"
                            elif changed_mode:
                                scroll_motion.rebase(finger_extension)
                            else:
                                amount = scroll_motion.update(finger_extension)
                                scroll_ticks = amount
                                scroll_intended_total += int(round(scroll_motion.last_requested))
                                try:
                                    sent = dispatch_scroll(amount)
                                    scroll_dispatched_total += sent
                                    if sent:
                                        last_scroll_ticks = sent
                                    scroll_last_reason = "dispatched" if sent else scroll_motion.blocked_reason()
                                except pyautogui.FailSafeException:
                                    mouse_error = "FAIL-SAFE: cursor reached screen corner; press F8 to re-enable"
                                    CONTROL_ENABLED.clear()
                                    print("AirMouse control OFF: PyAutoGUI corner fail-safe during scrolling")
                                    scroll_last_reason = "blocked by cursor corner fail-safe"
                                except Exception as exc:
                                    mouse_error = f"{type(exc).__name__}: {exc}"
                                    scroll_last_reason = f"dispatch failed: {type(exc).__name__}"
                            intended_x, intended_y = None, None
                        else:
                            if not scroll_candidate:
                                scroll_motion.rebase()
                        if not scroll_mode and not three_finger_suppressed:
                            if freeze_cursor and not was_locked:
                                locked_x, locked_y = aim_assist.lock(last_cursor)
                            if freeze_cursor:
                                intended_x, intended_y = locked_x, locked_y
                            else:
                                intended_x, intended_y = motion.map(index_tip.x, index_tip.y, screen_width, screen_height, now)
                                if pointing:
                                    # Fast hand motion is an explicit override; otherwise
                                    # preserve the mapper's output and apply a small bias.
                                    decisive = motion.speed > 1.15
                                    try:
                                        poll_now = time.perf_counter()
                                        if poll_now - last_position_poll >= 0.10:
                                            cached_physical_position = pyautogui.position()
                                            last_position_poll = poll_now
                                        actual = cached_physical_position
                                        if (actual is not None and last_issued is not None and
                                                math.hypot(actual.x - last_issued[0], actual.y - last_issued[1]) > 35):
                                            decisive = True  # physical mouse movement is an override
                                    except Exception:
                                        pass
                                    assisted, selected_target = aim_assist.update(
                                        (intended_x, intended_y), now, decisive=decisive
                                    )
                                    if target_lock.enabled:
                                        lock_overlay_state, _ = target_lock.update(
                                            (intended_x, intended_y), selected_target, now,
                                            decisive=decisive,
                                            on_screen=lambda t: pyautogui.onScreen(round(t.x), round(t.y)),
                                        )
                                    intended_x = min(screen_width - 1, max(0, round(assisted[0])))
                                    intended_y = min(screen_height - 1, max(0, round(assisted[1])))
                                else:
                                    motion.rebase()
                                    aim_assist.selected = None
                                    if not freeze_cursor:
                                        target_lock.release()
                                        lock_overlay_state = "NO TARGET"
                                    selected_target = None
                                if pointing:
                                    last_cursor = (intended_x, intended_y)
                                    if calibration_mode:
                                        if motion.speed < 0.15:
                                            slow_motion_frames += 1
                                        elif motion.speed > 1.0:
                                            fast_motion_frames += 1
                                        if last_calibration_index is not None:
                                            hand_delta = math.hypot(index_tip.x - last_calibration_index[0],
                                                                    index_tip.y - last_calibration_index[1])
                                            if hand_delta < 0.001:
                                                if stationary_anchor is None:
                                                    stationary_anchor = last_calibration_cursor or (intended_x, intended_y)
                                                stationary_drift_px = max(
                                                    stationary_drift_px,
                                                    math.hypot(intended_x - stationary_anchor[0],
                                                               intended_y - stationary_anchor[1]))
                                            else:
                                                stationary_drift_px = 0.0
                                                stationary_anchor = (intended_x, intended_y)
                                        last_calibration_index = (index_tip.x, index_tip.y)
                                        last_calibration_cursor = (intended_x, intended_y)
                        if click_now and not three_finger_suppressed and not STOP_REQUESTED.is_set():
                            try:
                                click_point = (locked_x, locked_y)
                                last_click_point = click_point
                                def record_click_positions(selected, actual):
                                    nonlocal last_actual_before_down
                                    last_actual_before_down = actual
                                sent_point = dispatch_controlled_click(
                                    CONTROL_ENABLED.is_set(), click_point,
                                    before_down=record_click_positions
                                )
                                if sent_point is None:
                                    click_dispatch = "REJECTED: CONTROL OFF"
                                    click_reason = "control was disabled before dispatch"
                                    print("DISPATCH BLOCKED: control disabled before dispatch")
                                    pinch_outcome_logged = True
                                else:
                                    last_issued = sent_point
                                    dispatch_count += 1
                                    click_dispatch = f"DISPATCHED @ {sent_point[0]}, {sent_point[1]} (activation unverified)"
                                    click_reason = "mouse events dispatched; target activation is not observable here"
                                    pinch_status = PinchDetector.CLICKED
                                    if target_lock.target is not None:
                                        lock_overlay_state = "CLICK SENT"
                                    mouse_error = "None"
                                    print(
                                        f"PINCH CLICK EVENT SENT: left down/up @ "
                                        f"{sent_point[0]}, {sent_point[1]} "
                                        f"(activation unverified)"
                                    )
                                    pinch_outcome_logged = True
                            except pyautogui.FailSafeException:
                                click_dispatch = "CLICK ERROR: FAIL-SAFE"
                                mouse_error = "FAIL-SAFE: cursor reached screen corner; press F8 to re-enable"
                                CONTROL_ENABLED.clear()
                                print("DISPATCH ERROR: FailSafeException: PyAutoGUI corner fail-safe")
                                print("AirMouse control OFF: PyAutoGUI corner fail-safe during pinch dispatch")
                                pinch_outcome_logged = True
                            except Exception as exc:
                                click_dispatch = f"REJECTED: {type(exc).__name__}: {exc}"
                                click_reason = "dispatch raised an exception"
                                mouse_error = f"{type(exc).__name__}: {exc}"
                                print(f"DISPATCH ERROR: {type(exc).__name__}: {exc}")
                                traceback.print_exc()
                                pinch_outcome_logged = True
                        elif (not scroll_mode and not three_finger_suppressed and pointing and
                              not freeze_cursor and not STOP_REQUESTED.is_set()):
                            try:
                                cursor_update_started = time.perf_counter()
                                move_cursor((intended_x, intended_y))
                                cursor_update_ms = (time.perf_counter() - cursor_update_started) * 1000
                                dispatch_ms = cursor_update_ms
                                last_issued = (intended_x, intended_y)
                                mouse_error = "None"
                            except pyautogui.FailSafeException:
                                mouse_error = "FAIL-SAFE: cursor reached screen corner; press F8 to re-enable"
                                CONTROL_ENABLED.clear()
                                print("AirMouse control OFF: PyAutoGUI corner fail-safe during cursor movement")
                            except Exception as exc:
                                mouse_error = f"{type(exc).__name__}: {exc}"
                        if not pinch_detector.locked:
                            locked_x = locked_y = None
                    else:
                        if click_now:
                            click_dispatch = "REJECTED: CONTROL OFF"
                            click_reason = "pinch detected while control disabled"
                            print("DISPATCH BLOCKED: control disabled")
                            pinch_outcome_logged = True
                        scroll_motion.rebase(finger_extension)
                        motion.rebase()
                        target_lock.release()
                        lock_overlay_state = "NO TARGET"
                        mouse_error = "None"
                    if (previous_pinch_state in (PinchDetector.FROZEN, PinchDetector.CLICKED) and
                            pinch_detector.state == PinchDetector.MOVING):
                        if not click_threshold_crossed and not pinch_outcome_logged:
                            print("THRESHOLD NOT REACHED")
                        pinch_outcome_logged = False
                        minimum_gap = separation
                        click_threshold_crossed = False
                else:
                    forward_pose = None
                    three_finger_scroll_status = "no hand; scroll inactive"
                    three_finger_feature.update(None, tracking=False)
                    three_finger_suppressed = (three_finger_enabled and
                                               three_finger_swipe.suppress_conflicting_actions)
                    scroll_gesture.update(False)
                    scroll_motion.rebase()
                    motion.rebase()
                    aim_assist.selected = None
                    target_lock.release()
                    lock_overlay_state = "NO TARGET"
                    pinch_detector.update(float("inf"), False, time.monotonic(),
                                          tracking_confidence=0.0)
                    selected_target = None
                    pinch_status = PinchDetector.WAITING

                if key_diagnostic and scroll_enabled and scroll_gesture.blocks_clicks(scroll_candidate):
                    DIAGNOSTIC_CLICK_REQUESTED.clear()
                    click_dispatch = "REJECTED: SCROLL MODE (K ignored)"
                    click_reason = "diagnostic click is disabled during scroll mode"
                elif key_diagnostic:
                    DIAGNOSTIC_CLICK_REQUESTED.clear()
                    if not CONTROL_ENABLED.is_set():
                        click_dispatch = "REJECTED: CONTROL OFF (K ignored)"
                        click_reason = "diagnostic key requires F8 control ON"
                    elif STOP_REQUESTED.is_set():
                        click_dispatch = "REJECTED: shutdown requested"
                        click_reason = "shutdown requested"
                    else:
                        point = ((locked_x, locked_y) if pinch_detector.locked and locked_x is not None
                                 else (last_cursor if intended_x is None else (intended_x, intended_y)))
                        last_click_point = point
                        try:
                            def record_diagnostic_positions(selected, actual):
                                nonlocal last_actual_before_down
                                last_actual_before_down = actual
                            dispatched = dispatch_controlled_click(
                                CONTROL_ENABLED.is_set(), point,
                                before_down=record_diagnostic_positions
                            )
                            if dispatched is None:
                                click_dispatch = "REJECTED: CONTROL OFF (K ignored)"
                                click_reason = "control was disabled before diagnostic dispatch"
                            else:
                                last_issued = dispatched
                                dispatch_count += 1
                                click_dispatch = f"K DISPATCHED @ {dispatched[0]}, {dispatched[1]} (activation unverified)"
                                click_reason = "diagnostic mouse events dispatched; target activation is not observable here"
                        except pyautogui.FailSafeException:
                            click_dispatch = "REJECTED: FAIL-SAFE"
                            click_reason = "PyAutoGUI fail-safe raised; control disabled"
                            CONTROL_ENABLED.clear()
                            print("AirMouse control OFF: PyAutoGUI corner fail-safe during diagnostic dispatch")
                        except Exception as exc:
                            click_dispatch = f"REJECTED: {type(exc).__name__}: {exc}"
                            click_reason = "diagnostic dispatch raised an exception"
                            print(f"DIAGNOSTIC DISPATCH ERROR: {type(exc).__name__}: {exc}")
                            traceback.print_exc()

                if ASSIST_TOGGLE_REQUESTED.is_set():
                    ASSIST_TOGGLE_REQUESTED.clear()
                    print(f"Magnetic aim assist {'ON' if aim_assist.toggle() else 'OFF'}")
                    target_lock.release()
                    lock_overlay_state = "NO TARGET"

                if PRECISION_TOGGLE_REQUESTED.is_set():
                    PRECISION_TOGGLE_REQUESTED.clear()
                    motion.adjust("precision")
                    print(f"Precision mode {'ON' if motion.precision_enabled else 'OFF'}")

                fps_now = time.perf_counter()
                frame_latency_ms = (fps_now - frame_started) * 1000
                perf.record(process_ms, dispatch_ms, frame_latency_ms)
                tracking_label = "TRACKING" if result.multi_hand_landmarks else "NO HAND"
                control_label = "CURSOR ON (F8)" if CONTROL_ENABLED.is_set() else "CURSOR OFF (F8)"
                mode_label = ("SCROLL" if scroll_mode and scroll_candidate else
                              "SCROLL EXIT" if scroll_mode else
                              "SCROLL ARMING" if scroll_candidate and scroll_enabled else
                              "CURSOR")
                cv2.putText(frame, f"{control_label} | {tracking_label} | {mode_label} (V) | scroll {'ON' if scroll_enabled else 'OFF'} | {motion.stabilization_preset} (P)",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 40), 2)
                direction_label = ("UP" if scroll_motion.direction > 0 else
                                   "DOWN" if scroll_motion.direction < 0 else "—")
                cv2.putText(frame, "Scroll: extend index+middle = UP; curl inward = DOWN; return to neutral",
                            (12, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                            (255, 220, 40), 1)
                scroll_signal = (scroll_motion.smoothed_extension
                                 if scroll_motion.smoothed_extension is not None else 0.0)
                scroll_anchor = (scroll_motion.anchor
                                 if scroll_motion.anchor is not None else 0.0)
                scroll_block = ("scroll disabled (V)" if not scroll_enabled else
                                "control off (F8)" if not CONTROL_ENABLED.is_set() else
                                "pinch aperture wins" if separation is not None and separation <= PINCH_RELEASE_THRESHOLD else
                                "show index + middle" if not scroll_candidate else
                                scroll_motion.blocked_reason())
                recognized_direction = ("UP" if scroll_motion.state == ScrollMotion.STROKE and scroll_motion.direction > 0 else
                                        "DOWN" if scroll_motion.state == ScrollMotion.STROKE and scroll_motion.direction < 0 else "—")
                cv2.putText(frame,
                            f"Reach raw {finger_extension:.3f} filt {scroll_signal:.3f} | dir {recognized_direction} lock {direction_label} | phase {scroll_motion.state} rearm {scroll_motion._rearm_count}/{scroll_motion.rearm_frames}",
                            (12, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                            (255, 220, 40), 1)
                cv2.putText(frame,
                            f"Px intended {scroll_intended_total:+d} | Quartz {scroll_dispatched_total:+d} (last {last_scroll_ticks:+d}) | stroke {scroll_motion.stroke_output:+d} clip {scroll_motion.last_clipped:+.1f} rev-supp {scroll_motion.last_reversal_suppressed}",
                            (12, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                            (255, 220, 40), 1)
                cv2.putText(frame,
                            f"Aim assist: {'ON' if aim_assist.enabled else 'OFF'} (M) | Target lock: {'ON' if target_lock.enabled else 'OFF'} (L)",
                            (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 40), 2)
                cv2.putText(frame, f"Pinch: {pinch_status}",
                            (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                            (0, 0, 255) if click_dispatch.startswith(("REJECTED", "CLICK ERROR")) else (40, 220, 40), 2)
                gap_text = "n/a" if not math.isfinite(current_gap) else f"{current_gap:.3f}"
                min_gap_text = "n/a" if not math.isfinite(minimum_gap) else f"{minimum_gap:.3f}"
                cv2.putText(frame,
                            f"Gap {gap_text} | min {min_gap_text} | click <= {pinch_detector.click_threshold:.2f}: {'YES' if click_threshold_crossed else 'NO'}",
                            (12, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 40), 1)
                height, width = frame.shape[:2]
                left, right, top, bottom = motion.bounds()
                region_in = bool(result.multi_hand_landmarks and motion.contains(
                    result.multi_hand_landmarks[0].landmark[8].x,
                    result.multi_hand_landmarks[0].landmark[8].y))
                cv2.rectangle(frame, (int(left * width), int(top * height)),
                              (int(right * width), int(bottom * height)), (255, 180, 0), 2)
                cv2.putText(frame, f"MOVEMENT CALIBRATION REGION ({'IN' if region_in else 'OUT'})",
                            (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 180, 0), 2)
                if debug_overlay or calibration_mode:
                    cv2.putText(frame, f"DEBUG (D) | Calibration metrics {'ON' if calibration_mode else 'OFF'} (C)",
                                (12, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 40), 1)
                    camera_fps_text = f"{camera_fps:.1f}" if camera_fps else "n/a"
                    requested_fps_text = f"{requested_camera_fps:.1f}" if requested_camera_fps > 0 else "unknown"
                    raw_point = ((index_tip.x, index_tip.y) if result.multi_hand_landmarks else None)
                    filtered_point = motion.filtered
                    smoothing_lag = perf.smoothing_lag_px(raw_point, filtered_point, screen_width, screen_height)
                    cv2.putText(frame, f"Cam {camera_fps_text} fps (backend {requested_fps_text}) {camera_width}x{camera_height} | read {camera_read_ms:.1f} ms | jitter {perf.interval_jitter_ms:.1f} ms | stale {perf.dropped}",
                                (12, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 40), 1)
                    cv2.putText(frame, f"Hand {process_ms:.1f} ms | cursor dispatch {dispatch_ms:.1f} ms | frame {frame_latency_ms:.1f} ms | filter offset {smoothing_lag:.1f} px",
                                (12, 326), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 40), 1)
                    pose_yes = bool(forward_pose and forward_pose.detected)
                    pose_score = forward_pose.confidence if forward_pose else 0.0
                    pose_reason = (forward_pose.reason if forward_pose else
                                   "off or tracking unavailable")
                    pose_tracking = "TRACKING" if result.multi_hand_landmarks else "LOST"
                    cv2.putText(frame, f"G Spaces {'ON' if three_finger_enabled else 'OFF'} | {pose_tracking} | forward pose {'YES' if pose_yes else 'NO'} ({pose_score:.2f}) | {pose_reason}",
                                (12, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 40), 1)
                    cv2.putText(frame, f"Swipe {three_finger_swipe.state} | dx {three_finger_swipe.displacement:+.2f} palm widths | dir {three_finger_swipe.direction} | last Space {three_finger_swipe.last_action}",
                                (12, 358), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 40), 1)
                    cv2.putText(frame, f"Suppression: {(three_finger_swipe.suppression_reason or 'none')[:100]}",
                                (12, 374), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 220, 40), 1)
                    pose_details = forward_pose.details if forward_pose else "no classifier result"
                    cv2.putText(frame, f"Pose metrics: {pose_details[:110]}",
                                (12, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 220, 40), 1)
                    cv2.putText(frame, f"Gesture arbitration: {three_finger_scroll_status[:110]}",
                                (12, 406), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 220, 40), 1)
                    cv2.putText(frame, f"Shortcut dispatch: {three_finger_dispatch_status[:110]}",
                                (12, 422), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 220, 40), 1)
                    cv2.putText(frame, f"Region {motion.region_size:.2f} | Sens {motion.sensitivity:.2f} | Speed {motion.speed:.3f}/s | Accel {'ON' if motion.acceleration_enabled else 'OFF'}",
                                (12, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 40), 1)
                    cv2.putText(frame, f"Pinch state {pinch_detector.state} | frozen {locked_x}, {locked_y}",
                                (12, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 40), 1)
                    cv2.putText(frame, f"Click point {last_click_point} | cursor before down {last_actual_before_down} | {click_reason[:76]}",
                                (12, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 40), 1)
                    cv2.putText(frame, f"Pinches {pinch_count} | dispatches {dispatch_count} | AX lookup {getattr(aim_assist.provider, 'last_lookup_seconds', 0.0)*1000:.1f} ms",
                                (12, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 40), 1)
                    if calibration_mode:
                        cv2.putText(frame, f"Stationary drift {stationary_drift_px:.1f}px | slow frames {slow_motion_frames} | fast frames {fast_motion_frames}",
                                    (12, 264), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 40), 1)
                        cv2.putText(frame, f"Cursor update {cursor_update_ms:.1f} ms | verify target activation manually",
                                    (12, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 40), 1)
                    cv2.putText(frame, f"Mouse {mouse_error[:76]} | target {selected_target.label if selected_target else 'none'} | freeze {'ON' if freeze_cursor else 'OFF'}",
                                (12, 242), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 40), 1)
                cv2.imshow("AirMouse - Esc/Q quits", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("k"), ord("K")):
                    if CONTROL_ENABLED.is_set():
                        DIAGNOSTIC_CLICK_REQUESTED.set()
                    else:
                        click_dispatch = "REJECTED: CONTROL OFF (K ignored)"
                        click_reason = "diagnostic key requires F8 control ON"
                if key in (ord("v"), ord("V")):
                    SCROLL_TOGGLE_REQUESTED.set()
                if key in (ord("g"), ord("G")):
                    THREE_FINGER_TOGGLE_REQUESTED.set()
                if key in (ord("d"), ord("D")):
                    debug_overlay = not debug_overlay
                elif key in (ord("c"), ord("C")):
                    calibration_mode = not calibration_mode
                    stationary_drift_px = 0.0
                    stationary_anchor = None
                    slow_motion_frames = fast_motion_frames = 0
                    pinch_count = dispatch_count = 0
                    last_calibration_index = last_calibration_cursor = None
                    print(f"Calibration metrics {'ON' if calibration_mode else 'OFF'}; use a stationary hold, slow/fast traversals, then deliberate test clicks. Activation must be checked in the target app.")
                # Each edit rebases motion history, preventing a gain-change jump.
                if key in (ord("["), ord("{")):
                    motion.adjust("region", -0.05)
                elif key in (ord("]"), ord("}")):
                    motion.adjust("region", 0.05)
                elif key in (ord("-"), ord("_")):
                    motion.adjust("sensitivity", -0.1)
                elif key in (ord("+"), ord("=")):
                    motion.adjust("sensitivity", 0.1)
                elif key in (ord("a"), ord("A")):
                    motion.adjust("acceleration")
                elif key in (ord("s"), ord("S")):
                    motion.adjust("stabilization")
                elif key in (ord("p"), ord("P")):
                    motion.adjust("preset")
                elif key in (ord("l"), ord("L")):
                    enabled = target_lock.toggle()
                    lock_overlay_state = "NO TARGET"
                    print(f"Target lock {'ON' if enabled else 'OFF'}")
    finally:
        STOP_REQUESTED.set()
        CONTROL_ENABLED.clear()
        close_targets = getattr(aim_assist.provider, "close", None)
        if close_targets is not None:
            close_targets()
        listener.stop()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
