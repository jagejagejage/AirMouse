import unittest

from aim_assist import AimAssist, Target, TargetLock


class MockTargets:
    def __init__(self, targets):
        self.targets = tuple(targets)

    def get_targets(self, now=None):
        return self.targets


class AimAssistTests(unittest.TestCase):
    def setUp(self):
        self.button = Target(100, 100, 30, 24, "AXButton", "Save")
        self.assist = AimAssist(MockTargets([self.button]))

    def test_recommended_aim_assist_default_is_enabled(self):
        self.assertTrue(AimAssist(MockTargets([self.button])).enabled)

    def test_near_target_is_selected_and_attracted(self):
        moved, target = self.assist.update((75, 100))
        self.assertIs(target, self.button)
        self.assertGreater(moved[0], 75)
        self.assertLess(moved[0], 100)

    def test_attraction_strength_increases_as_cursor_approaches(self):
        far, _ = self.assist.update((40, 100))
        self.assist.selected = None
        near, _ = self.assist.update((80, 100))
        far_ratio = (far[0] - 40) / (100 - 40)
        near_ratio = (near[0] - 80) / (100 - 80)
        self.assertGreater(near_ratio, far_ratio)

    def test_ambiguous_adjacent_targets_are_not_selected(self):
        self.assist.provider = MockTargets([
            Target(95, 100, 20, 20, "AXButton", "A"),
            Target(105, 100, 20, 20, "AXButton", "B"),
        ])
        moved, target = self.assist.update((100, 100))
        self.assertIsNone(target)
        self.assertEqual(moved, (100, 100))

    def test_hysteresis_retains_target_until_release_distance(self):
        self.assist.update((100, 100))
        other = Target(180, 100, 20, 20, "AXButton", "Other")
        self.assist.provider = MockTargets([self.button, other])
        _, target = self.assist.update((165, 100))
        self.assertIs(target, self.button)

    def test_decisive_movement_disengages(self):
        self.assist.update((100, 100))
        moved, target = self.assist.update((300, 100), decisive=True)
        self.assertIsNone(target)
        self.assertEqual(moved, (300, 100))
        self.assertIsNone(self.assist.selected)

    def test_pinch_locks_selected_assisted_position(self):
        self.assist.update((80, 100))
        point = self.assist.lock((85, 100))
        moved, target = self.assist.update((200, 100), locked=True)
        self.assertEqual(moved, point)
        self.assertIs(target, self.button)

    def test_disabled_assist_passes_cursor_through(self):
        self.assist.toggle()
        point, target = self.assist.update((80, 100))
        self.assertEqual(point, (80, 100))
        self.assertIsNone(target)


class MutableTargets:
    def __init__(self, targets):
        self.targets = tuple(targets)
        self.front_pid = 10

    def get_targets(self, now=None, force=False):
        return self.targets


class SnapshotTargets(MutableTargets):
    refresh_interval = 0.45

    def __init__(self, targets):
        super().__init__(targets)
        self.snapshot_age = 0.01
        self.refreshing = False
        self.live_pid = self.front_pid
        self.refresh_requests = 0

    def snapshot(self):
        return (self.targets, self.front_pid, self.snapshot_age, self.refreshing)

    def current_front_pid(self):
        return self.live_pid

    def get_targets(self, now=None, force=False):
        if force:
            self.refresh_requests += 1
        return self.targets


class TargetLockTests(unittest.TestCase):
    def setUp(self):
        self.target = Target(100, 100, 30, 24, "AXButton", "Save")
        self.provider = MutableTargets([self.target])
        self.assist = AimAssist(self.provider)
        self.lock = TargetLock(self.assist)
        self.lock.toggle()

    def test_target_lock_default_is_off(self):
        self.assertFalse(TargetLock(self.assist).enabled)

    def test_disabled_lock_update_does_not_read_accessibility_targets(self):
        class CountingProvider(MutableTargets):
            reads = 0

            def get_targets(self, now=None, force=False):
                self.reads += 1
                return super().get_targets(now, force)

        provider = CountingProvider([self.target])
        assist = AimAssist(provider)
        lock = TargetLock(assist)
        lock.update((100, 100), self.target, now=0)
        self.assertEqual(provider.reads, 0)

    def acquire(self):
        _, selected = self.assist.update((100, 100), now=0)
        self.assertEqual(self.lock.update((100, 100), selected, now=0)[0], "CANDIDATE")
        self.assertEqual(self.lock.update((100, 100), selected, now=0.151)[0], "TARGET LOCKED")

    def test_acquires_after_stable_dwell(self):
        _, selected = self.assist.update((100, 100), now=0)
        self.assertEqual(self.lock.update((100, 100), selected, now=0)[0], "CANDIDATE")
        self.assertEqual(self.lock.update((100, 100), selected, now=0.149)[0], "CANDIDATE")
        self.assertEqual(self.lock.update((100, 100), selected, now=0.15)[0], "TARGET LOCKED")

    def test_target_lock_can_acquire_with_magnetic_assist_off(self):
        self.assist.toggle()
        self.assertEqual(self.lock.update((100, 100), None, now=0)[0], "CANDIDATE")
        self.assertEqual(self.lock.update((100, 100), None, now=0.15)[0], "TARGET LOCKED")
        self.assertEqual(self.lock.click_point(on_screen=lambda point: True, now=0.2), (100, 100))

    def test_moving_away_before_dwell_cancels_candidate(self):
        _, selected = self.assist.update((100, 100), now=0)
        self.lock.update((100, 100), selected, now=0)
        self.assertEqual(self.lock.update((300, 300), None, now=0.1)[0], "NO TARGET")
        self.assertIsNone(self.lock.target)

    def test_ambiguity_is_not_locked(self):
        self.provider.targets = (self.target, Target(102, 100, 30, 24, "AXButton", "Other"))
        _, selected = self.assist.update((101, 100), now=0)
        self.assertIsNone(selected)
        self.assertEqual(self.lock.update((101, 100), selected, now=0)[0], "NO TARGET")

    def test_stale_or_offscreen_target_falls_back(self):
        self.acquire()
        self.provider.targets = ()
        self.assertIsNone(self.lock.click_point(on_screen=lambda p: True, now=0.2))
        self.assist.selected = None
        self.provider.targets = [self.target]
        self.acquire()
        self.assertIsNone(self.lock.click_point(on_screen=lambda p: False, now=0.2))

    def test_frontmost_app_change_releases_lock(self):
        self.acquire()
        self.provider.front_pid = 11
        self.assertIsNone(self.lock.click_point(on_screen=lambda p: True, now=0.2))
        self.assertIsNone(self.lock.target)

    def test_click_point_prefers_interior_center_and_is_fixed(self):
        self.acquire()
        point = self.lock.click_point(on_screen=lambda p: True, now=0.2)
        self.assertEqual(point, (100, 100))
        self.provider.targets = [Target(130, 100, 30, 24, "AXButton", "Save")]
        self.assertIsNone(self.lock.click_point(on_screen=lambda p: True, now=0.3))

    def test_background_snapshot_click_rejects_changed_foreground_app(self):
        self.provider = SnapshotTargets([self.target])
        self.assist.provider = self.provider
        self.lock = TargetLock(self.assist)
        self.lock.toggle()
        self.acquire()
        self.provider.live_pid = 11
        self.assertIsNone(self.lock.click_point(on_screen=lambda p: True))
        self.assertIsNone(self.lock.target)

    def test_background_snapshot_click_rejects_old_or_pending_lookup(self):
        self.provider = SnapshotTargets([self.target])
        self.assist.provider = self.provider
        self.lock = TargetLock(self.assist)
        self.lock.toggle()
        self.acquire()
        self.provider.snapshot_age = 0.3
        self.assertIsNone(self.lock.click_point(on_screen=lambda p: True))
        self.assertEqual(self.provider.refresh_requests, 1)
        self.provider.snapshot_age = 0.01
        self.provider.refreshing = True
        self.assertIsNone(self.lock.click_point(on_screen=lambda p: True))
        self.assertEqual(self.provider.refresh_requests, 1)

    def test_turning_off_releases_lock(self):
        self.acquire()
        self.lock.toggle()
        self.assertIsNone(self.lock.target)
        self.assertEqual(self.lock.update((100, 100), self.target, now=1)[0], "NO TARGET")

    def test_acquisition_requires_proximity_and_releases_on_decisive_motion(self):
        self.assertEqual(self.lock.update((300, 300), self.target, now=0)[0], "NO TARGET")
        self.acquire()
        self.assertEqual(self.lock.update((100, 100), self.target, now=1, decisive=True)[0], "NO TARGET")
        self.assertIsNone(self.lock.target)

    def test_candidate_dwell_restarts_after_app_switch(self):
        self.lock.update((100, 100), self.target, now=0)
        self.provider.front_pid = 11
        self.assertEqual(self.lock.update((100, 100), self.target, now=0.2)[0], "CANDIDATE")
        self.assertIsNone(self.lock.target)

    def test_acquired_target_change_releases_lock(self):
        self.acquire()
        self.provider.targets = [Target(100, 100, 30, 24, "AXButton", "Delete")]
        _, replacement = self.assist.update((100, 100), now=0.3)
        self.assertEqual(self.lock.update((100, 100), replacement, now=0.3)[0], "CANDIDATE")
        self.assertIsNone(self.lock.target)


if __name__ == "__main__":
    unittest.main()
