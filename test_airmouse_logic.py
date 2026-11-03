import unittest
from types import SimpleNamespace

from airmouse import (DEFAULT_SENSITIVITY, CursorMotion, PinchDetector,
                      ScrollGesture, ScrollMotion, dispatch_click,
                      dispatch_controlled_click, dispatch_scroll, post_quartz_scroll,
                      is_index_pointing, is_two_finger_scroll, move_cursor,
                      two_finger_extension)


class CursorMotionTests(unittest.TestCase):
    def test_precision_and_recommended_motion_defaults(self):
        cursor = CursorMotion()
        self.assertEqual(cursor.sensitivity, 0.85)
        self.assertEqual(cursor.sensitivity, DEFAULT_SENSITIVITY)
        self.assertEqual(cursor.stabilization_preset, "BALANCED")
        self.assertTrue(cursor.stabilization_enabled)
        self.assertFalse(cursor.precision_enabled)

    @staticmethod
    def move_at_speed(speed, acceleration=True):
        cursor = CursorMotion(region_size=0.55, acceleration_enabled=acceleration)
        cursor.map(0.5, 0.5, 2001, 1001, 0.0)
        cursor.map(0.5 + speed * 0.55 * 0.1, 0.5, 2001, 1001, 0.1)
        return (cursor.position[0] - 0.5) / (speed * 0.1)

    def test_tracking_region_edges_reach_screen_edges(self):
        cursor = CursorMotion(region_size=0.5)
        self.assertEqual(cursor.bounds(), (0.25, 0.75, 0.25, 0.75))
        expected = {
            (0.25, 0.5): (0, 400),
            (0.75, 0.5): (1000, 400),
            (0.5, 0.25): (500, 0),
            (0.5, 0.75): (500, 800),
        }
        for point, screen_point in expected.items():
            with self.subTest(point=point):
                cursor = CursorMotion(region_size=0.5)
                self.assertEqual(cursor.map(*point, 1001, 801), screen_point)

    def test_mapping_stays_inside_screen_bounds(self):
        cursor = CursorMotion()
        for i in range(101):
            x = i / 100
            y = 1 - x
            screen_x, screen_y = cursor.map(x, y, 1920, 1080, i / 30)
            self.assertGreaterEqual(screen_x, 0)
            self.assertLess(screen_x, 1920)
            self.assertGreaterEqual(screen_y, 0)
            self.assertLess(screen_y, 1080)

    def test_recommended_region_is_slightly_tighter(self):
        cursor = CursorMotion()
        self.assertEqual(cursor.region_size, 0.50)
        self.assertEqual(cursor.bounds(), (0.25, 0.75, 0.25, 0.75))

    def test_tracking_region_describes_movement_box_only(self):
        cursor = CursorMotion(region_size=0.5)
        self.assertTrue(cursor.contains(0.25, 0.75))
        self.assertFalse(cursor.contains(0.249, 0.5))
        # Coordinates outside the box clamp to screen edges instead of disabling mapping.
        self.assertEqual(cursor.map(0.0, 0.5, 1001, 801), (0, 400))

    def test_low_speed_motion_is_smooth_and_small(self):
        cursor = CursorMotion(region_size=0.55)
        outputs = [cursor.map(0.5 + i * 0.0002, 0.5, 2001, 1001, i * 0.1)[0]
                   for i in range(11)]
        steps = [b - a for a, b in zip(outputs, outputs[1:])]
        self.assertTrue(all(step >= 0 for step in steps))
        self.assertLess(max(steps), 3)
        self.assertGreater(outputs[-1], outputs[0])

    def test_tiny_deliberate_adjustments_accumulate_beyond_deadzone(self):
        cursor = CursorMotion(region_size=0.55, acceleration_enabled=False)
        cursor.map(0.5, 0.5, 2001, 1001, 0.0)
        initial = cursor.position[0]
        for i in range(1, 61):
            cursor.map(0.5 + i * 0.0000005, 0.5, 2001, 1001, i * 0.03)
        self.assertGreater(cursor.position[0], initial)

    def test_rapid_movement_gets_higher_gain(self):
        slow = self.move_at_speed(0.04)
        fast = self.move_at_speed(1.2)
        self.assertGreater(fast, slow)

    def test_acceleration_curve_is_continuous(self):
        before = self.move_at_speed(0.499)
        at = self.move_at_speed(0.500)
        after = self.move_at_speed(0.501)
        self.assertLess(abs(after - before), 0.01)
        self.assertGreater(before, 0)
        self.assertGreater(after, before)

    def test_acceleration_can_be_disabled_for_constant_sensitivity(self):
        slow = self.move_at_speed(0.04, acceleration=False)
        fast = self.move_at_speed(1.2, acceleration=False)
        self.assertAlmostEqual(fast / slow, 1.0, delta=0.01)

    def test_stationary_jitter_is_suppressed(self):
        cursor = CursorMotion()
        origin = cursor.map(0.5, 0.5, 2001, 1001, 0.0)
        for i in range(1, 31):
            cursor.map(0.5 + (0.000001 if i % 2 else -0.000001), 0.5,
                       2001, 1001, i / 30)
        self.assertLessEqual(abs(cursor.map(0.5, 0.5, 2001, 1001, 1.1)[0] - origin[0]), 1)

    def test_slow_sustained_movement_accumulates_out_of_stationary_hold(self):
        cursor = CursorMotion(acceleration_enabled=False)
        cursor.map(0.5, 0.5, 2001, 1001, 0.0)
        start = cursor.position[0]
        for i in range(1, 61):
            cursor.map(0.5 + i * 0.0000005, 0.5, 2001, 1001, i / 30)
        self.assertGreater(cursor.position[0], start)

    def test_fast_motion_remains_more_responsive_than_slow_motion(self):
        slow = CursorMotion(acceleration_enabled=False)
        fast = CursorMotion(acceleration_enabled=False)
        slow.map(0.5, 0.5, 2001, 1001, 0.0)
        fast.map(0.5, 0.5, 2001, 1001, 0.0)
        slow.map(0.5005, 0.5, 2001, 1001, 0.1)
        for i in range(1, 6):
            fast.map(0.5 + i * 0.002, 0.5, 2001, 1001, i * 0.01)
        self.assertGreater(fast.position[0] - 0.5, slow.position[0] - 0.5)

    def test_rebase_after_hand_loss_does_not_jump(self):
        cursor = CursorMotion()
        cursor.map(0.5, 0.5, 2001, 1001, 0.0)
        cursor.map(0.51, 0.5, 2001, 1001, 0.1)
        before = cursor.position
        cursor.rebase()
        self.assertEqual(cursor.map(0.8, 0.8, 2001, 1001, 2.0),
                         (round(before[0] * 2000), round(before[1] * 1000)))

    def test_stabilization_can_be_toggled_and_rebases_filter(self):
        cursor = CursorMotion()
        cursor.map(0.5, 0.5, 1001, 1001, 0.0)
        cursor.adjust("stabilization")
        self.assertFalse(cursor.stabilization_enabled)
        self.assertIsNone(cursor.filter_x.value)
        cursor.adjust("stabilization")
        self.assertTrue(cursor.stabilization_enabled)

    def test_presets_cycle_and_keep_default_sensitivity(self):
        cursor = CursorMotion()
        self.assertEqual(cursor.stabilization_preset, "BALANCED")
        self.assertEqual(cursor.sensitivity, 0.85)
        for expected in ("STABLE", "RESPONSIVE", "BALANCED"):
            cursor.adjust("preset")
            self.assertEqual(cursor.stabilization_preset, expected)

    def test_tiny_motion_starts_promptly_without_stationary_hold(self):
        cursor = CursorMotion(acceleration_enabled=False)
        start = cursor.map(0.5, 0.5, 2001, 1001, 0.0)[0]
        cursor.map(0.50001, 0.5, 2001, 1001, 1 / 30)
        self.assertGreater(cursor.position[0], 0.5)

    def test_post_pause_motion_has_no_stale_displacement_jump(self):
        cursor = CursorMotion(acceleration_enabled=False)
        cursor.map(0.5, 0.5, 2001, 1001, 0.0)
        before = cursor.map(0.51, 0.5, 2001, 1001, 0.1)
        after_pause = cursor.map(0.51, 0.5, 2001, 1001, 2.0)
        self.assertEqual(after_pause, before)
        cursor.map(0.511, 0.5, 2001, 1001, 2.033)
        self.assertGreater(cursor.position[0], before[0] / 2000)

    def test_sensitivity_change_rebases_without_resetting_position(self):
        cursor = CursorMotion()
        cursor.map(0.5, 0.5, 1001, 1001, 0.0)
        cursor.map(0.51, 0.5, 1001, 1001, 0.1)
        before = cursor.position
        cursor.adjust("sensitivity", 0.2)
        self.assertEqual(cursor.position, before)
        self.assertIsNone(cursor.previous_raw)
        self.assertEqual(cursor.map(0.6, 0.5, 1001, 1001, 0.2),
                         (round(before[0] * 1000), round(before[1] * 1000)))


class PinchDetectorTests(unittest.TestCase):
    def test_open_freeze_click_release(self):
        d = PinchDetector()
        self.assertEqual(d.update(0.9), ("OPEN DETECTED", False, False))
        self.assertEqual(d.update(0.9), ("READY", False, False))
        self.assertEqual(d.update(0.5), ("FROZEN", False, True))
        self.assertEqual(d.update(0.15), ("CLICKED", True, True))
        self.assertEqual(d.update(0.60), ("READY", False, False))

    def test_fast_pinch_freezes_and_clicks_in_one_update(self):
        d = PinchDetector()
        d.update(0.9)
        self.assertEqual(d.update(0.15), ("CLICKED", True, True))

    def test_slow_pinch_freezes_before_contact(self):
        d = PinchDetector()
        d.update(0.9)
        self.assertEqual(d.update(0.5), ("FROZEN", False, True))
        self.assertEqual(d.update(0.35), ("FROZEN", False, True))
        self.assertEqual(d.update(0.15), ("CLICKED", True, True))

    def test_clicks_at_configured_threshold_and_keeps_release_hysteresis(self):
        d = PinchDetector()
        d.update(0.9)
        self.assertEqual(d.update(0.55), ("FROZEN", False, True))
        self.assertEqual(d.update(0.20), ("CLICKED", True, True))
        self.assertEqual(d.update(0.59), ("CLICKED", False, True))
        self.assertEqual(d.update(0.60), ("READY", False, False))

    def test_exactly_one_click_until_release(self):
        d = PinchDetector()
        d.update(0.9)
        self.assertTrue(d.update(0.15)[1])
        self.assertFalse(d.update(0.1)[1])
        self.assertFalse(d.update(0.5)[1])
        self.assertEqual(d.update(0.8), ("READY", False, False))
        self.assertTrue(d.update(0.15)[1])

    def test_hand_entering_closed_waits_until_open_and_closes_again(self):
        d = PinchDetector()
        self.assertEqual(d.update(0.188), ("WAITING FOR OPEN", False, False))
        self.assertEqual(d.update(0.30), ("OPEN DETECTED", False, False))
        self.assertEqual(d.update(0.1), ("CLICKED", True, True))

    def test_close_gap_without_prior_opening_cannot_click(self):
        d = PinchDetector()
        self.assertEqual(d.update(0.188), ("WAITING FOR OPEN", False, False))
        self.assertEqual(d.update(0.131), ("WAITING FOR OPEN", False, False))
        self.assertEqual(d.update(0.31), ("OPEN DETECTED", False, False))
        self.assertEqual(d.update(0.188), ("CLICKED", True, True))

    def test_tracking_loss_resets_and_requires_open(self):
        d = PinchDetector()
        d.update(0.9)
        d.update(0.5)
        self.assertEqual(d.update(0.1, tracking_confidence=0.2),
                         ("WAITING FOR OPEN", False, False))
        self.assertEqual(d.update(0.1), ("WAITING FOR OPEN", False, False))
        self.assertEqual(d.update(0.3), ("OPEN DETECTED", False, False))
        self.assertEqual(d.update(0.1), ("CLICKED", True, True))

    def test_threshold_order_is_validated(self):
        with self.assertRaises(ValueError):
            PinchDetector(freeze_threshold=0.1, click_threshold=0.2)


class ScrollTests(unittest.TestCase):
    @staticmethod
    def hand(index_extended, middle_extended):
        points = [SimpleNamespace(x=0.0, y=0.0) for _ in range(21)]
        for (tip, pip), extended in zip(((8, 6), (12, 10), (16, 14), (20, 18)),
                                        (index_extended, middle_extended, False, False)):
            points[pip] = SimpleNamespace(x=2.0, y=0.0)
            points[tip] = SimpleNamespace(x=3.0 if extended else 1.0, y=0.0)
        return points

    def test_two_extended_fingers_select_scroll_and_one_selects_pointing(self):
        two_fingers = self.hand(True, True)
        one_finger = self.hand(True, False)
        self.assertTrue(is_two_finger_scroll(two_fingers))
        self.assertFalse(is_index_pointing(two_fingers))
        self.assertFalse(is_two_finger_scroll(one_finger))
        self.assertTrue(is_index_pointing(one_finger))

    def test_scroll_pose_tolerates_ring_pinky_variation_and_rejects_pinch(self):
        points = self.hand(True, True)
        points[16] = SimpleNamespace(x=3.0, y=0.0)
        points[20] = SimpleNamespace(x=3.0, y=0.0)
        self.assertTrue(is_two_finger_scroll(points, .8))
        self.assertFalse(is_two_finger_scroll(points, .55))

    def test_matched_curled_fingers_can_start_scroll_mode(self):
        self.assertTrue(is_two_finger_scroll(self.hand(False, False), .8))
        self.assertFalse(is_two_finger_scroll(self.hand(True, False), .8))

    def test_scroll_gesture_uses_entry_and_exit_hysteresis(self):
        gesture = ScrollGesture(enter_frames=3, exit_frames=2)
        self.assertFalse(gesture.update(True))
        self.assertFalse(gesture.update(True))
        self.assertTrue(gesture.blocks_clicks(candidate=True))
        self.assertTrue(gesture.update(True))
        self.assertTrue(gesture.active)
        self.assertTrue(gesture.blocks_clicks())
        self.assertFalse(gesture.update(False))
        self.assertTrue(gesture.update(False))
        self.assertFalse(gesture.active)
        self.assertFalse(gesture.blocks_clicks())

    def test_outward_extension_scrolls_up_and_return_never_reverses(self):
        scroll = ScrollMotion(gain=1000, start_threshold=0.01, rearm_threshold=0.015)
        scroll.rebase(0.50)
        self.assertGreater(scroll.update(0.53, now=1.0), 0)
        self.assertEqual(scroll.state, ScrollMotion.STROKE)
        scroll.update(0.55, now=1.03)
        returned = [scroll.update(v, now=1.03 + i * .03)
                    for i, v in enumerate((0.53, 0.50, 0.49, 0.50, 0.50, 0.50))]
        self.assertTrue(all(value <= 0 for value in returned))
        self.assertEqual(scroll.state, ScrollMotion.ARMED)

    def test_inward_curl_scrolls_down(self):
        scroll = ScrollMotion(gain=1000, start_threshold=0.01)
        scroll.rebase(0.5)
        self.assertLess(scroll.update(0.47, now=1.0), 0)

    def test_default_single_stroke_submits_useful_symmetric_pixels(self):
        totals = []
        for sign in (1, -1):
            scroll = ScrollMotion()
            scroll.rebase(.5)
            now = 1.0
            sent = []
            for i in range(12):
                now += 1 / 30
                sent.append(scroll.update(.5 + sign * (.07 * min(i + 1, 8) / 8), now))
            totals.append(sum(sent))
        self.assertGreaterEqual(totals[0], 100)
        self.assertLessEqual(totals[0], 200)
        self.assertAlmostEqual(totals[0], -totals[1], delta=2)

    def test_small_stroke_scales_below_large_stroke(self):
        def total(distance):
            scroll = ScrollMotion()
            scroll.rebase(.5)
            return sum(scroll.update(.5 + distance * min(i + 1, 8) / 8,
                                     1 + (i + 1) / 30) for i in range(12))
        self.assertGreater(total(.07), total(.025))

    def test_rate_cap_reports_clipping_but_does_not_erase_stroke(self):
        scroll = ScrollMotion()
        scroll.rebase(.5)
        amount = scroll.update(.56, now=1.0)
        self.assertLessEqual(abs(amount), 48)
        self.assertGreater(abs(scroll.last_clipped), 0)
        self.assertGreater(abs(scroll.last_requested), abs(amount))

    def test_repeated_same_direction_strokes_and_intentional_alternation(self):
        scroll = ScrollMotion(gain=1000, start_threshold=.01, rearm_threshold=.015)
        scroll.rebase(.5)
        now = 1.0
        outputs = []
        for target in (.54, .5, .5, .5, .5, .54, .5, .5, .5, .5,
                       .46, .5, .5, .5, .5, .46):
            now += .04
            outputs.append(scroll.update(target, now=now))
        self.assertTrue(any(v > 0 for v in outputs))
        self.assertTrue(any(v < 0 for v in outputs))
        self.assertIn(scroll.state, (ScrollMotion.RETURN, ScrollMotion.ARMED,
                                     ScrollMotion.STROKE))

    def test_direction_remains_locked_through_reversal_and_no_pause_backlog(self):
        scroll = ScrollMotion(gain=1000, start_threshold=.01)
        scroll.rebase(.5)
        first = scroll.update(.55, now=1.0)
        self.assertGreater(first, 0)
        # Reverse is suppressed until return settles near neutral for four frames.
        out = [scroll.update(v, now=1.0 + i * .03)
               for i, v in enumerate((.53, .50, .48, .50, .50, .50, .50, .46), 1)]
        self.assertFalse(any(v < 0 for v in out[:7]))
        self.assertLess(out[-1], 0)

    def test_five_consecutive_strokes_each_direction(self):
        for sign in (-1, 1):
            scroll = ScrollMotion(gain=1200, start_threshold=.008)
            scroll.rebase(.5)
            now, totals = 1.0, []
            for _ in range(5):
                for i in range(1, 8):
                    now += .03
                    scroll.update(.5 + sign * .05 * i / 7, now)
                totals.append(scroll.stroke_output)
                for value in (.5, .5, .5, .5):
                    now += .03
                    scroll.update(value, now)
            self.assertTrue(all(sign * total > 0 for total in totals))

    def test_frame_rate_and_pause_do_not_create_large_delayed_burst(self):
        def run(dt):
            scroll = ScrollMotion(gain=1000, start_threshold=.005)
            scroll.rebase(.5)
            total = 0
            for i in range(1, 9):
                total += scroll.update(.5 + .05 * i / 8, 1 + i * dt)
            return total, scroll
        totals = [run(dt)[0] for dt in (.016, .033, .05)]
        self.assertLess(max(totals) - min(totals), 35)
        _, paused = run(.033)
        self.assertEqual(paused.update(.56, now=4.0), 0)
        self.assertEqual(paused.state, ScrollMotion.ARMED)

    def test_slow_and_fast_strokes_are_bounded_and_frame_rate_aware(self):
        for dt in (.016, .033, .08):
            scroll = ScrollMotion(gain=1000, start_threshold=.005)
            scroll.rebase(.5)
            now = 1.0
            emitted = []
            for i in range(1, 8):
                now += dt
                emitted.append(scroll.update(.5 + .006 * i, now=now))
            self.assertTrue(any(v > 0 for v in emitted))
            self.assertLessEqual(max(emitted), 900 * dt + 1)

    def test_return_phase_does_not_emit_opposite_direction_and_always_rearms(self):
        scroll = ScrollMotion(gain=1000, start_threshold=.01, rearm_threshold=.02)
        scroll.rebase(.5)
        scroll.update(.55, now=1.0)
        self.assertEqual(scroll.update(.50, now=1.03), 0)
        self.assertEqual(scroll.update(.45, now=1.06), 0)
        self.assertIn(scroll.state, (ScrollMotion.RETURN, ScrollMotion.ARMED))
        for i in range(6):
            scroll.update(.5, now=1.09 + i * .03)
        self.assertEqual(scroll.state, ScrollMotion.ARMED)

    def test_small_motion_with_jitter_can_trigger_without_large_burst(self):
        scroll = ScrollMotion(gain=900, start_threshold=.008)
        scroll.rebase(.5)
        values = [scroll.update(v, now=1 + i * .025)
                  for i, v in enumerate((.503, .507, .511, .515, .519))]
        self.assertTrue(any(v > 0 for v in values))
        self.assertLessEqual(max(values), 23)

    def test_small_reverse_landmark_jitter_does_not_end_outward_stroke(self):
        scroll = ScrollMotion(gain=900, start_threshold=.008, rearm_threshold=.015)
        scroll.rebase(.5)
        now = 1.0
        for value in (.52, .519, .521, .518, .522):
            now += .03
            scroll.update(value, now=now)
        self.assertEqual(scroll.state, ScrollMotion.STROKE)

    def test_temporary_invalid_landmark_signal_does_not_emit(self):
        scroll = ScrollMotion()
        scroll.rebase(.5)
        self.assertEqual(scroll.update(float("nan"), now=1), 0)
        self.assertEqual(scroll.state, ScrollMotion.ARMED)

    def test_scroll_block_reason_reports_current_phase(self):
        scroll = ScrollMotion()
        scroll.rebase(.5)
        self.assertEqual(scroll.blocked_reason(), "ready")
        scroll.update(.54, now=1)
        self.assertIn("scrolling", scroll.blocked_reason())
        scroll.update(.5, now=1.03)
        self.assertIn("return", scroll.blocked_reason())

    def test_finger_relative_signal_ignores_global_hand_translation(self):
        points = [SimpleNamespace(x=0.0, y=0.0) for _ in range(21)]
        points[0] = SimpleNamespace(x=0.0, y=0.0)
        points[9] = SimpleNamespace(x=0.0, y=1.0)
        for tip, mcp in ((8, 5), (12, 9)):
            points[mcp] = SimpleNamespace(x=0.0, y=1.0)
            points[tip] = SimpleNamespace(x=0.0, y=1.2)
        baseline = two_finger_extension(points)
        translated = [SimpleNamespace(x=p.x + 8.0, y=p.y - 4.0) for p in points]
        self.assertAlmostEqual(two_finger_extension(translated), baseline)
        rotated = [SimpleNamespace(x=-p.y, y=p.x) for p in points]
        self.assertAlmostEqual(two_finger_extension(rotated), baseline)
        points[8] = SimpleNamespace(x=0.0, y=1.4)
        points[12] = SimpleNamespace(x=0.0, y=1.4)
        self.assertGreater(two_finger_extension(points), baseline)

    def test_scroll_transition_suppresses_pinch_click_until_pointing_returns(self):
        gesture = ScrollGesture(enter_frames=2, exit_frames=2)
        self.assertFalse(gesture.update(True))
        self.assertTrue(gesture.blocks_clicks(candidate=True))
        self.assertTrue(gesture.update(True))
        self.assertTrue(gesture.blocks_clicks())
        self.assertFalse(gesture.update(False))
        self.assertTrue(gesture.blocks_clicks())
        self.assertTrue(gesture.update(False))
        self.assertFalse(gesture.blocks_clicks())

    def test_mocked_scroll_sends_wheel_only_and_zero_sends_nothing(self):
        calls = []

        class MockMouse:
            def scroll(self, amount):
                calls.append(("scroll", amount))

            def __getattr__(self, name):
                if name in ("moveTo", "mouseDown", "mouseUp"):
                    raise AssertionError(f"unexpected mouse action: {name}")
                raise AttributeError(name)

        self.assertEqual(dispatch_scroll(0, MockMouse()), 0)
        self.assertEqual(dispatch_scroll(3, MockMouse()), 3)
        self.assertEqual(dispatch_scroll(-2, MockMouse()), -2)
        self.assertEqual(calls, [("scroll", 3), ("scroll", -2)])

    def test_quartz_uses_pixel_units_one_wheel_and_preserves_sign(self):
        class Quartz:
            kCGScrollEventUnitPixel = "pixel"
            kCGHIDEventTap = "hid"

            def __init__(self):
                self.events = []

            def CGEventCreateScrollWheelEvent(self, source, unit, count, amount):
                self.events.append(("create", source, unit, count, amount))
                return (unit, amount)

            def CGEventPost(self, tap, event):
                self.events.append(("post", tap, event))

        quartz = Quartz()
        self.assertEqual(post_quartz_scroll(120, quartz), 120)
        self.assertEqual(post_quartz_scroll(-120, quartz), -120)
        self.assertEqual(quartz.events, [
            ("create", None, "pixel", 1, 120), ("post", "hid", ("pixel", 120)),
            ("create", None, "pixel", 1, -120), ("post", "hid", ("pixel", -120)),
        ])


class ClickDispatchTests(unittest.TestCase):
    def test_normal_cursor_move_skips_only_the_post_call_pause(self):
        calls = []

        class MockMouse:
            def moveTo(self, x, y, **kwargs):
                calls.append((x, y, kwargs))

        move_cursor((12.8, 34.2), MockMouse())
        self.assertEqual(calls, [(12, 34, {"_pause": False})])

    def test_dispatch_uses_one_frozen_point_and_orders_down_before_up(self):
        calls = []

        class MockMouse:
            def moveTo(self, x, y):
                calls.append(("move", x, y))

            def position(self):
                return type("Point", (), {"x": 123, "y": 456})()

            def mouseDown(self, button):
                calls.append(("down", button))

            def mouseUp(self, button):
                calls.append(("up", button))

        self.assertEqual(dispatch_click((123.8, 456.2), MockMouse()), (123, 456))
        self.assertEqual(calls, [("move", 123, 456), ("down", "left"), ("up", "left")])

    def test_guarded_shared_dispatch_reports_actual_position_before_down(self):
        calls = []

        class MockMouse:
            def moveTo(self, x, y):
                calls.append(("move", x, y))

            def position(self):
                return type("Point", (), {"x": 321, "y": 654})()

            def mouseDown(self, button):
                calls.append(("down", button))

            def mouseUp(self, button):
                calls.append(("up", button))

        observed = []
        point = dispatch_controlled_click(True, (321, 654), MockMouse(),
                                          before_down=lambda selected, actual: observed.append((selected, actual)))
        self.assertEqual(point, (321, 654))
        self.assertEqual(observed, [((321, 654), (321, 654))])
        self.assertEqual(calls, [("move", 321, 654), ("down", "left"), ("up", "left")])

    def test_dispatch_uses_actual_position_when_system_rounds_move(self):
        calls = []

        class MockMouse:
            def moveTo(self, x, y):
                calls.append(("move", x, y))

            def position(self):
                return type("Point", (), {"x": 99, "y": 100})()

            def mouseDown(self, button):
                calls.append(("down", button))

            def mouseUp(self, button):
                calls.append(("up", button))

        observed = []
        point = dispatch_click(
            (100, 100), MockMouse(),
            before_down=lambda selected, actual: observed.append((selected, actual)),
        )
        self.assertEqual(point, (99, 100))
        self.assertEqual(observed, [((100, 100), (99, 100))])
        self.assertEqual(calls, [("move", 100, 100), ("down", "left"), ("up", "left")])

    def test_guarded_dispatch_rejects_when_control_is_off_without_mouse_io(self):
        class ForbiddenMouse:
            def __getattr__(self, name):
                raise AssertionError(f"mouse I/O attempted: {name}")

        self.assertIsNone(dispatch_controlled_click(False, (5, 6), ForbiddenMouse()))

    def test_mouse_up_is_attempted_if_mouse_down_raises(self):
        calls = []

        class MockMouse:
            def moveTo(self, x, y):
                calls.append("move")

            def position(self):
                return type("Point", (), {"x": 1, "y": 2})()

            def mouseDown(self, button):
                calls.append("down")
                raise RuntimeError("event failure")

            def mouseUp(self, button):
                calls.append("up")

        with self.assertRaisesRegex(RuntimeError, "event failure"):
            dispatch_click((1, 2), MockMouse())
        self.assertEqual(calls, ["move", "down", "up"])

    def test_type_error_during_mocked_down_still_attempts_mouse_up(self):
        calls = []

        class MockMouse:
            def moveTo(self, x, y):
                calls.append("move")

            def position(self):
                return type("Point", (), {"x": 3, "y": 4})()

            def mouseDown(self, button):
                calls.append(("down", button))
                raise TypeError("mocked dispatch argument failure")

            def mouseUp(self, button):
                calls.append(("up", button))

        with self.assertRaisesRegex(TypeError, "mocked dispatch argument failure"):
            dispatch_controlled_click(True, (3, 4), MockMouse())
        self.assertEqual(calls, ["move", ("down", "left"), ("up", "left")])


if __name__ == "__main__":
    unittest.main()
