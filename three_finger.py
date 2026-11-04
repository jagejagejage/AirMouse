"""Experimental forward three-finger Space swipe geometry and state machine."""
from dataclasses import dataclass
import math


FORWARD_POSE_THRESHOLD = 0.58
POSE_ARM_FRAMES = 4
POSE_LOSS_GRACE_FRAMES = 3
SWIPE_DISTANCE_PALM_WIDTHS = 0.75
SWIPE_MIN_STEPS = 2
SWIPE_MAX_VERTICAL_RATIO = 0.70
SWIPE_RESET_FRAMES = 3
# Keep this aligned with the cv2.flip(frame, 1) preprocessing in airmouse.py.
CAMERA_MIRRORED = True
# Set this to True if Space direction should oppose horizontal preview motion.
INVERT_SPACE_DIRECTION = False


def _xyz(point):
    return (float(point.x), float(point.y), float(getattr(point, "z", 0.0)))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    length = _norm(a)
    return tuple(v / length for v in a) if length > 1e-8 else (0.0, 0.0, 0.0)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _clamp01(value):
    return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class ForwardPose:
    detected: bool
    confidence: float
    palm_center: tuple | None
    palm_width: float
    reason: str
    details: str = ""


def classify_forward_three_finger(landmarks, *, threshold=FORWARD_POSE_THRESHOLD,
                                  thumb_index_separation=None):
    """Score index/middle/ring extended toward camera using relative 3D geometry.

    MediaPipe z is relative and noisy. The classifier combines 3D chain
    straightness, camera-depth advancement, palm-plane orientation, relaxed
    pinky, and non-pinching thumb/index spacing. It intentionally returns a
    confidence even for rejected poses so D can help tune live trials.
    """
    if landmarks is None or len(landmarks) < 21:
        return ForwardPose(False, 0.0, None, 0.0, "tracking unavailable")
    p = [_xyz(point) for point in landmarks]
    if not all(math.isfinite(value) for point in p for value in point):
        return ForwardPose(False, 0.0, None, 0.0, "invalid landmark coordinates")
    palm_width = _norm(_sub(p[17], p[5]))
    if palm_width < 1e-5:
        return ForwardPose(False, 0.0, None, 0.0, "palm width unavailable")
    palm_center = tuple(sum(p[i][axis] for i in (5, 9, 13, 17)) / 4
                        for axis in range(3))
    across = _sub(p[17], p[5])
    along = _sub(p[9], p[0])
    normal_vector = _cross(across, along)
    palm_normal = _unit(normal_vector)
    # A near edge-on palm still has a useful normal, but a normal aimed straight
    # at camera is inconsistent with fingers travelling along camera depth.
    palm_orientation = (_clamp01(1.0 - abs(palm_normal[2]) / 0.85)
                        if _norm(normal_vector) > 1e-6 else 0.0)

    def finger(tip, dip, pip, mcp):
        joints = (mcp, pip, dip, tip)
        lengths = [_norm(_sub(p[b], p[a])) for a, b in zip(joints, joints[1:])]
        total = sum(lengths)
        direct = _norm(_sub(p[tip], p[mcp]))
        straight = _clamp01((direct / max(total, 1e-8) - 0.68) / 0.30)
        segments = [_unit(_sub(p[b], p[a])) for a, b in zip(joints, joints[1:])]
        bends = [_clamp01((_dot(a, b) - 0.15) / 0.75)
                 for a, b in zip(segments, segments[1:])]
        joint_score = sum(bends) / len(bends)
        direction = _unit(_sub(p[tip], p[mcp]))
        # MediaPipe normalized landmark z becomes more negative toward camera.
        forward = _clamp01(((-direction[2]) - 0.12) / 0.58)
        return straight * joint_score, forward, straight

    finger_values = [finger(*ids) for ids in ((8, 7, 6, 5), (12, 11, 10, 9),
                                               (16, 15, 14, 13))]
    extended = [min(straightness, forwardness) for straightness, forwardness, _ in finger_values]
    core_score = sum(extended) / 3

    pinky_score, pinky_forward, pinky_straight = finger(20, 19, 18, 17)
    pinky_relaxed = _clamp01(1.0 - max(pinky_score, pinky_forward * pinky_straight))
    thumb_gap = _norm(_sub(p[4], p[8])) / palm_width
    thumb_relaxed = _clamp01((thumb_gap - 0.18) / 0.18)
    confidence = (0.72 * core_score + 0.14 * palm_orientation +
                  0.08 * pinky_relaxed + 0.06 * thumb_relaxed)
    # Requiring all three fingers independently avoids a strong average masking
    # a folded finger; the side constraints reject scroll, open palm, and pinch.
    pinch_clear = (thumb_index_separation is None or thumb_index_separation > 0.20)
    detected = (confidence >= threshold and min(extended) >= 0.42 and
                palm_orientation >= 0.12 and pinky_relaxed >= 0.30 and
                thumb_gap >= 0.18 and pinch_clear)
    reason = ("forward three-finger pose" if detected else
              "pinky extended" if pinky_relaxed < 0.30 else
              "thumb-index too close" if thumb_gap < 0.18 or not pinch_clear else
              "three forward fingers not established")
    details = (f"core {core_score:.2f} min {min(extended):.2f} palm {palm_orientation:.2f} "
               f"pinky {pinky_relaxed:.2f} thumb {thumb_gap:.2f} "
               f"pinch {'clear' if pinch_clear else 'blocked'}")
    return ForwardPose(detected, confidence, palm_center, palm_width, reason, details)


class ThreeFingerSwipe:
    """One Space-switch action per stable pose and deliberate palm swipe."""
    IDLE, ARMING, ARMED, SWIPING, FIRED, RESET = (
        "IDLE", "ARMING", "ARMED", "SWIPING", "FIRED", "RESET")

    def __init__(self, *, arm_frames=POSE_ARM_FRAMES, distance=SWIPE_DISTANCE_PALM_WIDTHS,
                 loss_grace=POSE_LOSS_GRACE_FRAMES, reset_frames=SWIPE_RESET_FRAMES,
                 camera_mirrored=CAMERA_MIRRORED,
                 invert_direction=INVERT_SPACE_DIRECTION):
        self.arm_frames = arm_frames
        self.distance = distance
        self.loss_grace = loss_grace
        self.reset_frames = reset_frames
        self.camera_mirrored = camera_mirrored
        self.invert_direction = invert_direction
        self.reset()

    def reset(self):
        self.state = self.IDLE
        self.pose_frames = self.loss_frames = self.release_frames = 0
        self.pose_confirmed = False
        self.anchor = None
        self.palm_width = 0.0
        self.displacement = 0.0
        self.direction = "—"
        self.consistent_steps = 0
        self._last_dx = 0.0
        self.suppression_reason = ""
        self.last_action = "none"

    def update(self, pose, *, tracking=True):
        """Return left/right action or None. Pose may be ForwardPose or a bool."""
        detected = bool(tracking and pose and (pose.detected if isinstance(pose, ForwardPose) else pose))
        center = pose.palm_center if isinstance(pose, ForwardPose) else None
        width = pose.palm_width if isinstance(pose, ForwardPose) else 0.0
        self.suppression_reason = ""
        if self.state in (self.FIRED, self.RESET):
            if detected:
                self.state = self.RESET
                self.release_frames = 0
                self.suppression_reason = "consume post-swipe return; release pose to rearm"
            else:
                self.release_frames += 1
                if self.release_frames >= self.reset_frames:
                    self.reset()
                else:
                    self.state = self.RESET
                    self.suppression_reason = "awaiting stable pose release"
            return None

        if not detected:
            self.loss_frames += 1
            if self.state in (self.IDLE, self.ARMING):
                self.pose_frames = 0
            if self.loss_frames > self.loss_grace:
                self.reset()
                self.suppression_reason = "tracking/pose lost; swipe cancelled"
            else:
                self.suppression_reason = "pose flicker grace"
            return None

        self.loss_frames = 0
        self.pose_frames += 1
        if self.pose_frames >= 2:
            self.pose_confirmed = True
        if self.pose_frames < self.arm_frames:
            if self.state not in (self.ARMED, self.SWIPING):
                self.state = self.ARMING
            self.suppression_reason = "confirming forward pose"
            return None
        if self.state in (self.IDLE, self.ARMING):
            self.state = self.ARMED
            self.anchor = center
            self.palm_width = width
            self.displacement = 0.0
            self.consistent_steps = 0
            self._last_dx = 0.0
            self.suppression_reason = "three-finger pose armed"
            return None
        if center is None or self.anchor is None or self.palm_width <= 1e-8:
            self.state = self.ARMED
            return None

        raw_dx = center[0] - self.anchor[0]
        dx = raw_dx if self.camera_mirrored else -raw_dx
        if self.invert_direction:
            dx = -dx
        dy = center[1] - self.anchor[1]
        self.displacement = dx / self.palm_width
        step = dx / self.palm_width - self._last_dx
        if abs(step) >= 0.025:
            if not self.direction or self.direction == "—":
                self.direction = "right" if step > 0 else "left"
                self.consistent_steps = 1
            elif (step > 0) == (self.direction == "right"):
                self.consistent_steps += 1
            else:
                self.consistent_steps = max(0, self.consistent_steps - 1)
        self._last_dx = dx / self.palm_width
        self.state = self.SWIPING if abs(self.displacement) > 0.12 else self.ARMED
        if abs(dy) / self.palm_width > max(0.30, abs(self.displacement) * SWIPE_MAX_VERTICAL_RATIO):
            self.suppression_reason = "vertical movement rejected"
            self.direction = "—"
            self.consistent_steps = 0
            return None
        signed_displacement = self.displacement if self.direction == "right" else -self.displacement
        if (signed_displacement >= self.distance and
                self.consistent_steps >= SWIPE_MIN_STEPS and self.direction != "—"):
            self.state = self.FIRED
            self.last_action = self.direction
            self.release_frames = 0
            self.suppression_reason = "swipe recognized; shortcut dispatch pending"
            return self.direction
        return None

    @property
    def suppress_conflicting_actions(self):
        return (self.state in (self.ARMED, self.SWIPING, self.FIRED, self.RESET) or
                self.pose_confirmed)


class ThreeFingerFeature:
    """Disabled-by-default wrapper that guarantees OFF means no gesture work."""
    def __init__(self, *, swipe=None):
        self.enabled = False
        self.swipe = swipe or ThreeFingerSwipe()
        self.pose = None

    def toggle(self):
        self.enabled = not self.enabled
        self.swipe.reset()
        self.pose = None
        return self.enabled

    def disable(self):
        self.enabled = False
        self.swipe.reset()
        self.pose = None

    def update(self, landmarks=None, *, tracking=True, thumb_index_separation=None):
        if not self.enabled:
            self.swipe.reset()
            self.pose = None
            return None
        self.pose = (classify_forward_three_finger(
            landmarks, thumb_index_separation=thumb_index_separation)
                     if tracking and landmarks is not None else None)
        return self.swipe.update(self.pose, tracking=tracking)


def dispatch_space_switch(direction, keyboard_module):
    """Send one documented Mission Control shortcut through pynput."""
    if direction not in ("left", "right"):
        raise ValueError("direction must be 'left' or 'right'")
    arrow = keyboard_module.Key.left if direction == "left" else keyboard_module.Key.right
    controller = keyboard_module.Controller()
    controller.press(keyboard_module.Key.ctrl)
    try:
        controller.press(arrow)
        controller.release(arrow)
    finally:
        controller.release(keyboard_module.Key.ctrl)
