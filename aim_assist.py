"""Local macOS Accessibility target discovery and gentle cursor attraction."""

import math
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    x: float
    y: float
    width: float
    height: float
    role: str = "control"
    label: str = ""


class MacAccessibilityTargets:
    """Cached, bounded AX tree reader. Unavailable platforms return no targets."""

    def __init__(self, refresh_interval=0.45, max_nodes=240, max_stale=0.75):
        self.refresh_interval = refresh_interval
        self.max_nodes = max_nodes
        self.max_stale = max_stale
        self.targets = ()
        self.refreshed_at = 0.0
        self.front_pid = None
        self.available = False
        self.last_lookup_seconds = 0.0
        self.lookup_count = 0
        self.last_lookup_nodes = 0
        self._lock = threading.Lock()
        self._refresh = threading.Event()
        self._inflight = False
        self._closed = threading.Event()
        try:
            import Quartz
            from AppKit import NSWorkspace
            self.ax, self.workspace = Quartz, NSWorkspace
            self.available = True
            self._refresh.set()
            self._worker = threading.Thread(target=self._refresh_loop, daemon=True,
                                            name="AirMouse-AX-refresh")
            self._worker.start()
        except (ImportError, AttributeError):
            self.ax = self.workspace = None
            self._worker = None

    def get_targets(self, now=None, force=False):
        now = time.monotonic() if now is None else now
        if not self.available:
            return ()
        # Never wait for AX from the camera thread. Serve only a short-lived
        # immutable snapshot while one bounded refresh runs on its own thread.
        with self._lock:
            age = now - self.refreshed_at
            targets = self.targets if age <= self.max_stale else ()
            should_refresh = force or age >= self.refresh_interval
        if should_refresh:
            self._refresh.set()
        return targets

    def snapshot(self):
        """Return one internally consistent cache snapshot and its age."""
        with self._lock:
            age = time.monotonic() - self.refreshed_at if self.refreshed_at else float("inf")
            fresh = age <= self.max_stale
            return (self.targets if fresh else (), self.front_pid if fresh else None,
                    age, self._inflight or self._refresh.is_set())

    def current_front_pid(self):
        """Check the foreground app without traversing its Accessibility tree."""
        try:
            app = self.workspace.sharedWorkspace().frontmostApplication()
            return app.processIdentifier() if app else None
        except Exception:
            return None

    def _refresh_loop(self):
        while not self._closed.is_set():
            self._refresh.wait(self.refresh_interval)
            with self._lock:
                self._refresh.clear()
                self._inflight = True
            if self._closed.is_set():
                with self._lock:
                    self._inflight = False
                break
            started = time.perf_counter()
            try:
                app = self.workspace.sharedWorkspace().frontmostApplication()
                pid = app.processIdentifier() if app else None
                targets = self._read_app(pid) if pid else ()
            except Exception:
                # AX can fail when an app exits or doesn't expose a tree.
                pid, targets = None, ()
            elapsed = time.perf_counter() - started
            with self._lock:
                self.targets = targets
                self.front_pid = pid
                self.refreshed_at = time.monotonic()
                self.last_lookup_seconds = elapsed
                self.lookup_count += 1
                self._inflight = False

    def close(self):
        self._closed.set()
        self._refresh.set()
        if self._worker and self._worker is not threading.current_thread():
            self._worker.join(timeout=max(1.0, self.refresh_interval * 2))

    def _read_app(self, pid):
        self._nodes_seen = 0
        try:
            return self._read_app_tree(pid)
        finally:
            with self._lock:
                self.last_lookup_nodes = self._nodes_seen

    def _read_app_tree(self, pid):
        q = self.ax
        root = q.AXUIElementCreateApplication(pid)
        queue, found, seen = [root], [], 0
        while queue and seen < self.max_nodes:
            element = queue.pop(0)
            seen += 1
            role = self._attribute(element, q.kAXRoleAttribute)
            if role in ("AXButton", "AXCloseButton", "AXMinimizeButton", "AXZoomButton",
                        "AXFullScreenButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
                        "AXComboBox", "AXTextField", "AXTextArea", "AXLink", "AXMenuButton",
                        "AXSlider", "AXTab"):
                enabled = self._attribute(element, q.kAXEnabledAttribute)
                try:
                    actions = q.AXUIElementCopyActionNames(element, None)
                    actions = actions[1] if isinstance(actions, tuple) else actions
                except Exception:
                    actions = ()
                if enabled is False or not any(a in ("AXPress", "AXShowMenu", "AXPick", "AXConfirm")
                                                for a in (actions or ())):
                    continue
                position = self._attribute(element, q.kAXPositionAttribute)
                size = self._attribute(element, q.kAXSizeAttribute)
                rect = self._rect(position, size)
                if rect and rect[2] > 0 and rect[3] > 0:
                    label = self._attribute(element, q.kAXTitleAttribute) or ""
                    found.append(Target(rect[0] + rect[2] / 2, rect[1] + rect[3] / 2,
                                        rect[2], rect[3], role, str(label)))
            children = self._attribute(element, q.kAXChildrenAttribute)
            if isinstance(children, (tuple, list)):
                queue.extend(children[: self.max_nodes - seen])
        self._nodes_seen = seen
        return tuple(found)

    def _attribute(self, element, name):
        try:
            error, value = self.ax.AXUIElementCopyAttributeValue(element, name, None)
            return value if error == 0 else None
        except Exception:
            return None

    def _rect(self, position, size):
        try:
            p_ok, p = self.ax.AXValueGetValue(position, self.ax.kAXValueCGPointType, None)
            s_ok, s = self.ax.AXValueGetValue(size, self.ax.kAXValueCGSizeType, None)
            if p_ok and s_ok:
                return float(p.x), float(p.y), float(s.width), float(s.height)
        except Exception:
            pass
        return None


class AimAssist:
    """Select a nearby control, gently bias toward it, and retain selection."""

    def __init__(self, provider=None, radius=115, release_radius=165,
                 max_strength=0.24, ambiguity_margin=18):
        self.provider = provider or MacAccessibilityTargets()
        self.radius = radius
        self.release_radius = release_radius
        self.max_strength = max_strength
        self.ambiguity_margin = ambiguity_margin
        self.enabled = True
        self.selected = None
        self.locked_target = None

    @staticmethod
    def _distance(point, target):
        # Distance to the rectangle, so large controls don't attract from afar.
        dx = max(abs(point[0] - target.x) - target.width / 2, 0)
        dy = max(abs(point[1] - target.y) - target.height / 2, 0)
        return math.hypot(dx, dy)

    @staticmethod
    def _rank_distance(point, target):
        """Prefer native traffic-light AX roles when distance is comparable."""
        distance = AimAssist._distance(point, target)
        if target.role in ("AXCloseButton", "AXMinimizeButton", "AXZoomButton",
                           "AXFullScreenButton"):
            return max(0.0, distance - 22.0)
        return distance

    def update(self, point, now=None, decisive=False, locked=False):
        if not self.enabled or decisive:
            self.selected = None
            self.locked_target = None
            return point, None
        if locked and self.locked_target is not None:
            return self.locked_target, self.selected
        targets = self.provider.get_targets(now)
        if self.selected is not None and self.selected not in targets:
            self.selected = None
        current_distance = self._distance(point, self.selected) if self.selected else float("inf")
        if self.selected and current_distance <= self.release_radius:
            target = self.selected
        else:
            ranked = sorted(((self._rank_distance(point, t), t) for t in targets),
                            key=lambda item: item[0])
            eligible = [(d, t) for d, t in ranked if d <= self.radius]
            target = None
            if eligible:
                # Ambiguous adjacent controls are left alone unless one is clearly nearer.
                if len(eligible) == 1 or eligible[1][0] - eligible[0][0] >= self.ambiguity_margin:
                    target = eligible[0][1]
            self.selected = target
        if target is None:
            self.locked_target = None
            return point, None
        d = self._distance(point, target)
        # Smooth quadratic ramp: zero at radius, modest near the target.
        strength = self.max_strength * max(0.0, 1.0 - d / self.radius) ** 2
        assisted = (point[0] + (target.x - point[0]) * strength,
                    point[1] + (target.y - point[1]) * strength)
        return assisted, target

    def lock(self, point):
        self.locked_target = point if self.enabled and self.selected is not None else None
        return self.locked_target or point

    def toggle(self):
        self.enabled = not self.enabled
        self.selected = self.locked_target = None
        return self.enabled


class TargetLock:
    """Optional dwell-to-lock state layered over AimAssist target selection."""

    def __init__(self, aim_assist, dwell=0.15):
        self.aim_assist = aim_assist
        self.dwell = dwell
        self.enabled = False
        self.candidate = None
        self.candidate_since = None
        self.target = None
        self.app_token = None
        self.candidate_app_token = None

    @staticmethod
    def _same(a, b):
        return (a is not None and b is not None and a.role == b.role and
                a.label == b.label and abs(a.x - b.x) <= 3 and
                abs(a.y - b.y) <= 3 and abs(a.width - b.width) <= 3 and
                abs(a.height - b.height) <= 3)

    def release(self):
        self.candidate = self.candidate_since = self.target = self.app_token = None
        self.candidate_app_token = None

    def update(self, point, selected, now=None, decisive=False, on_screen=None):
        now = time.monotonic() if now is None else now
        if not self.enabled or decisive:
            self.release()
            return "NO TARGET", None
        provider = self.aim_assist.provider
        targets = provider.get_targets(now)
        if not self.aim_assist.enabled:
            ranked = sorted(((AimAssist._distance(point, target), target)
                             for target in targets if AimAssist._distance(point, target) <= self.aim_assist.radius),
                            key=lambda item: item[0])
            if ranked and (len(ranked) == 1 or
                           ranked[1][0] - ranked[0][0] >= self.aim_assist.ambiguity_margin):
                selected = ranked[0][1]
            else:
                selected = None
        app_token = getattr(provider, "front_pid", None)
        if self.target is not None:
            current = next((t for t in targets if self._same(self.target, t)), None)
            if app_token != self.app_token or current is None:
                self.release()
            elif AimAssist._distance(point, current) > self.aim_assist.release_radius:
                self.release()
            else:
                self.target = current
                return "TARGET LOCKED", current
        if selected is None:
            self.candidate = self.candidate_since = None
            self.candidate_app_token = None
            return "NO TARGET", None
        fresh = next((t for t in targets if self._same(selected, t)), None)
        if fresh is None:
            self.candidate = self.candidate_since = None
            self.candidate_app_token = None
            return "NO TARGET", None
        if AimAssist._distance(point, fresh) > self.aim_assist.radius:
            self.candidate = self.candidate_since = None
            self.candidate_app_token = None
            return "NO TARGET", None
        if on_screen is not None and not on_screen(fresh):
            self.candidate = self.candidate_since = None
            return "NO TARGET", None
        if not self._same(self.candidate, fresh):
            self.candidate, self.candidate_since = fresh, now
            self.candidate_app_token = app_token
            return "CANDIDATE", fresh
        if app_token != self.candidate_app_token:
            self.candidate_since = now
            self.candidate_app_token = app_token
            return "CANDIDATE", fresh
        if now - self.candidate_since >= self.dwell:
            self.target, self.app_token = fresh, app_token
            return "TARGET LOCKED", fresh
        return "CANDIDATE", fresh

    def click_point(self, on_screen=None, now=None):
        """Return the current safe center only if the acquired AX target is live."""
        if not self.enabled or self.target is None:
            return None
        provider = self.aim_assist.provider
        if hasattr(provider, "snapshot"):
            targets, front_pid, age, refreshing = provider.snapshot()
            # Target clicks require a recent, completed AX snapshot and a
            # foreground-app check at dispatch time. A pending refresh means
            # the cache may describe the app that just lost focus.
            if refreshing or age > min(provider.refresh_interval, 0.20):
                provider.get_targets(now, force=True)
                self.release()
                return None
            if provider.current_front_pid() != front_pid:
                self.release()
                return None
        else:
            try:
                targets = provider.get_targets(now, force=True)
            except TypeError:
                targets = provider.get_targets(now)
            front_pid = getattr(provider, "front_pid", None)
        if front_pid != self.app_token:
            self.release()
            return None
        live = next((t for t in targets if self._same(self.target, t)), None)
        if live is None:
            self.release()
            return None
        point = (round(live.x), round(live.y))
        if live.width <= 0 or live.height <= 0 or (on_screen and not on_screen(point)):
            self.release()
            return None
        return point

    def toggle(self):
        self.enabled = not self.enabled
        self.release()
        return self.enabled
