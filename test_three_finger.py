import unittest
from types import SimpleNamespace

from three_finger import (ForwardPose, ThreeFingerFeature, ThreeFingerSwipe,
                          classify_forward_three_finger, dispatch_space_switch)


def forward_hand(*, index=True, middle=True, ring=True, pinky=False, pinch=False):
    """Foreshortened 3D pose: the fingers advance mostly along negative z."""
    points = [SimpleNamespace(x=.5, y=.6, z=0.0, visibility=1.0) for _ in range(21)]
    points[0] = SimpleNamespace(x=.50, y=.60, z=0.0, visibility=1.0)
    mcps = {5: (.44, .60, -.12), 9: (.49, .60, -.13),
            13: (.54, .61, -.12), 17: (.60, .62, -.12)}
    for i, xyz in mcps.items():
        points[i] = SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2], visibility=1.0)
    for (mcp, pip, dip, tip), extended, offset in zip(
            ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)),
            (index, middle, ring, pinky), (0.0, .006, .012, .018)):
        base = mcps[mcp]
        if extended:
            chain = ((base[0] + offset, base[1], base[2] - .07),
                     (base[0] + offset, base[1], base[2] - .15),
                     (base[0] + offset, base[1], base[2] - .23))
        else:
            chain = ((base[0] + .035, base[1] + .01, base[2] - .035),
                     (base[0] + .015, base[1] + .03, base[2] - .02),
                     (base[0] - .015, base[1] + .005, base[2] + .025))
        for idx, xyz in zip((pip, dip, tip), chain):
            points[idx] = SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2], visibility=1.0)
    # Relaxed thumb lies apart from index. Pinch case moves it onto the index tip.
    thumb_tip = points[8] if pinch else SimpleNamespace(x=.37, y=.64, z=-.18, visibility=1.0)
    points[1] = SimpleNamespace(x=.39, y=.65, z=-.05, visibility=1.0)
    points[2] = SimpleNamespace(x=.38, y=.65, z=-.09, visibility=1.0)
    points[3] = SimpleNamespace(x=thumb_tip.x, y=thumb_tip.y, z=thumb_tip.z, visibility=1.0)
    points[4] = SimpleNamespace(x=thumb_tip.x, y=thumb_tip.y, z=thumb_tip.z, visibility=1.0)
    return points


def pose_at(x, y=.6, width=.16):
    return ForwardPose(True, .95, (x, y, -.1), width, "fixture")


class ForwardPoseClassifierTests(unittest.TestCase):
    def test_forward_pose_recognizes_foreshortened_three_fingers(self):
        pose = classify_forward_three_finger(forward_hand())
        self.assertTrue(pose.detected, pose)
        self.assertGreaterEqual(pose.confidence, .58)

    def test_upright_fingertips_are_not_required(self):
        hand = forward_hand()
        self.assertLess(hand[8].y - hand[5].y, .01)
        self.assertTrue(classify_forward_three_finger(hand).detected)

    def test_single_two_finger_pinch_open_palm_and_fist_are_rejected(self):
        self.assertFalse(classify_forward_three_finger(
            forward_hand(index=True, middle=False, ring=False)).detected)
        self.assertFalse(classify_forward_three_finger(
            forward_hand(index=True, middle=True, ring=False)).detected)
        self.assertFalse(classify_forward_three_finger(forward_hand(pinch=True)).detected)
        self.assertFalse(classify_forward_three_finger(
            forward_hand(index=True, middle=True, ring=True, pinky=True)).detected)
        self.assertFalse(classify_forward_three_finger(
            forward_hand(index=False, middle=False, ring=False)).detected)

    def test_upright_only_pose_does_not_pass_without_forward_depth(self):
        hand = forward_hand()
        for i in (6, 7, 8, 10, 11, 12, 14, 15, 16):
            hand[i] = SimpleNamespace(x=hand[i].x, y=hand[i].y - .12, z=hand[i - 1].z,
                                      visibility=1.0)
        self.assertFalse(classify_forward_three_finger(hand).detected)

    def test_rejected_pose_exposes_gate_metrics_for_live_diagnosis(self):
        pose = classify_forward_three_finger(
            forward_hand(index=True, middle=True, ring=False))
        self.assertFalse(pose.detected)
        self.assertTrue(pose.reason)
        for metric in ("core", "min", "palm", "pinky", "thumb", "pinch"):
            self.assertIn(metric, pose.details)


class ThreeFingerSwipeTests(unittest.TestCase):
    @staticmethod
    def arm(gesture, x=.5):
        for _ in range(4):
            gesture.update(pose_at(x))

    def run_swipe(self, sign):
        gesture = ThreeFingerSwipe()
        self.arm(gesture)
        actions = []
        for offset in (.04, .08, .12, .16):
            action = gesture.update(pose_at(.5 + sign * offset))
            if action:
                actions.append(action)
        return gesture, actions

    def test_left_and_right_swipes_dispatch_one_action_each(self):
        _, left_actions = self.run_swipe(-1)
        _, right_actions = self.run_swipe(1)
        self.assertEqual(left_actions, ["left"])
        self.assertEqual(right_actions, ["right"])

    def test_return_movement_and_endpoint_hold_never_repeat_or_reverse(self):
        gesture, actions = self.run_swipe(1)
        for _ in range(20):
            self.assertIsNone(gesture.update(pose_at(.66)))
        self.assertIsNone(gesture.update(pose_at(.60)))
        self.assertIsNone(gesture.update(pose_at(.50)))
        self.assertIsNone(gesture.update(pose_at(.40)))
        self.assertEqual(actions, ["right"])

    def test_explicit_release_rearms_for_another_deliberate_swipe(self):
        gesture, actions = self.run_swipe(1)
        for _ in range(3):
            gesture.update(None, tracking=False)
        self.assertEqual(gesture.state, gesture.IDLE)
        self.arm(gesture, x=.5)
        action = None
        for offset in (.04, .08, .12, .16):
            action = gesture.update(pose_at(.5 - offset)) or action
        self.assertEqual(actions, ["right"])
        self.assertEqual(action, "left")

    def test_jitter_vertical_motion_tracking_loss_and_pose_flicker_are_safe(self):
        gesture = ThreeFingerSwipe()
        self.arm(gesture)
        for offset in (.001, -.001, .002, 0):
            self.assertIsNone(gesture.update(pose_at(.5 + offset)))
        self.assertIsNone(gesture.update(pose_at(.5, y=.68)))
        self.assertEqual(gesture.suppression_reason, "vertical movement rejected")
        self.assertIsNone(gesture.update(None, tracking=False))
        self.assertIsNone(gesture.update(pose_at(.5)))  # one-frame flicker is tolerated
        for _ in range(4):
            self.assertIsNone(gesture.update(None, tracking=False))
        self.assertEqual(gesture.state, gesture.IDLE)

    def test_direction_inversion_is_explicitly_configurable(self):
        gesture = ThreeFingerSwipe(invert_direction=True)
        self.arm(gesture)
        action = None
        for offset in (.04, .08, .12, .16):
            action = gesture.update(pose_at(.5 + offset)) or action
        self.assertEqual(action, "left")

    def test_disabled_feature_does_not_classify_or_start_a_swipe(self):
        feature = ThreeFingerFeature()
        self.assertFalse(feature.enabled)
        self.assertIsNone(feature.update(forward_hand()))
        self.assertEqual(feature.swipe.state, feature.swipe.IDLE)
        self.assertTrue(feature.toggle())
        self.assertIsNone(feature.update(forward_hand()))
        self.assertEqual(feature.swipe.state, feature.swipe.ARMING)
        self.assertFalse(feature.toggle())
        self.assertEqual(feature.swipe.state, feature.swipe.IDLE)

    def test_pose_suppression_starts_after_two_stable_frames_and_pinch_wins(self):
        feature = ThreeFingerFeature()
        feature.toggle()
        feature.update(forward_hand(), thumb_index_separation=.8)
        self.assertFalse(feature.swipe.suppress_conflicting_actions)
        feature.update(forward_hand(), thumb_index_separation=.8)
        self.assertTrue(feature.swipe.suppress_conflicting_actions)
        # The real pinch ratio is passed through, so a detected click pose is
        # never mistaken for the forward-finger classifier.
        feature.update(forward_hand(), thumb_index_separation=.2)
        self.assertFalse(feature.pose.detected)
        self.assertTrue(feature.swipe.suppress_conflicting_actions)

    def test_space_dispatch_uses_mocked_control_arrow_shortcut(self):
        calls = []

        class Key:
            ctrl = "ctrl"
            left = "left"
            right = "right"

        class Controller:
            def press(self, key):
                calls.append(("press", key))

            def release(self, key):
                calls.append(("release", key))

        dispatch_space_switch("left", SimpleNamespace(Key=Key, Controller=Controller))
        self.assertEqual(calls, [("press", "ctrl"), ("press", "left"),
                                 ("release", "left"), ("release", "ctrl")])

    def test_recognition_is_reported_as_pending_dispatch_not_already_sent(self):
        gesture = ThreeFingerSwipe()
        self.arm(gesture)
        action = None
        for offset in (.04, .08, .12, .16):
            action = gesture.update(pose_at(.5 + offset)) or action
            if action:
                break
        self.assertEqual(action, "right")
        self.assertEqual(gesture.suppression_reason,
                         "swipe recognized; shortcut dispatch pending")


if __name__ == "__main__":
    unittest.main()
