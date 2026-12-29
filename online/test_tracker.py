"""Causality, recovery and orientation checks using synthetic single-worm masks."""

import unittest

import cv2
import numpy as np

from .benchmark import compare
from .tracker import OnlineTracker


def straight():
    image = np.zeros((160, 256), np.uint8)
    cv2.line(image, (110, 80), (235, 80), 190, 10)
    return image


def interrupted():
    image = straight()
    cv2.circle(image, (165, 80), 2, 0, -1)
    return image


class TrackerTests(unittest.TestCase):
    def test_current_image_and_recovery(self):
        for fit_all, source in [(True, "WT-refine"), (False, "IR")]:
            with self.subTest(fit_all=fit_all):
                tracker = OnlineTracker(fit_all=fit_all)
                result = tracker.update(straight())
                self.assertEqual(result.source, source)
                self.assertEqual(result.points.shape, (100, 2))
                self.assertEqual(result.points.dtype, np.float32)
                np.testing.assert_allclose(result.points[[0, -1]], [[110, 80], [235, 80]], atol=4)
                folded = tracker.update_mask(interrupted() > 0)
                self.assertEqual(folded.source, "WT")
                self.assertGreater(folded.coverage, .90)
                lengths = np.linalg.norm(np.diff(folded.points, axis=0), axis=1)
                np.testing.assert_allclose(lengths, lengths.mean(), atol=.0001)

    def test_future_frames_cannot_change_prefix(self):
        tracker = OnlineTracker()
        images = [straight(), interrupted()]
        prefix = [tracker.update_mask(im) for im in images]
        before = [result.points.copy() for result in prefix]
        for image in [np.fliplr(straight()), np.zeros_like(straight()), straight()]:
            tracker.update_mask(image)
        tracker.reset()
        for image, result, expected in zip(images, prefix, before):
            np.testing.assert_array_equal(result.points, expected)
            repeated = tracker.update_mask(image)
            np.testing.assert_array_equal(repeated.points, expected)
            self.assertEqual(repeated.source, result.source)

    def test_mutating_a_result_and_warmup_do_not_change_state(self):
        tracker = OnlineTracker()
        other = OnlineTracker()
        tracker.update_mask(straight()).points[:] = np.nan
        tracker.warmup()
        other.update_mask(straight())
        actual = tracker.update_mask(interrupted())
        expected = other.update_mask(interrupted())
        np.testing.assert_array_equal(actual.points, expected.points)

    def test_missing_reacquisition_and_resize(self):
        tracker = OnlineTracker()
        tracker.update(straight())
        empty = np.zeros_like(straight())
        noise = empty.copy()
        noise[2:6, 2:6] = 1
        for frame in (empty, noise, np.ones_like(empty)):
            result = tracker.update_mask(frame)
            self.assertEqual(result.source, "missing")
            self.assertTrue(result.review)
            self.assertTrue(np.isnan(result.points).all())
        self.assertIsNone(tracker.previous)
        self.assertEqual(tracker.update(straight()).source, "WT-refine")
        resized = np.pad(straight(), 20)
        np.testing.assert_array_equal(tracker.update(resized).points,
                                      OnlineTracker().update(resized).points)
        self.assertEqual(tracker.update(empty).source, "missing")

    def test_cold_start_with_self_contact(self):
        loop = np.zeros_like(straight())
        cv2.circle(loop, (117, 80), 22, 255, 10)
        cv2.line(loop, (139, 80), (212, 80), 255, 10)
        result = OnlineTracker().update_mask(loop)
        self.assertEqual(result.source, "WT")
        self.assertTrue(result.review)
        self.assertGreater(result.coverage, .9)

    def test_newly_visible_tip_during_contact(self):
        tracker = OnlineTracker()
        tracker.update_mask(straight())
        mask = np.zeros_like(straight())
        cv2.line(mask, (110, 80), (210, 80), 255, 10)
        cv2.line(mask, (210, 80), (230, 56), 255, 8)
        cv2.circle(mask, (165, 80), 2, 0, -1)
        result = tracker.update_mask(mask)
        self.assertEqual(result.source, "WT")
        np.testing.assert_allclose(result.points[-1], [230, 56], atol=6)

    def test_bad_inputs(self):
        tracker = OnlineTracker()
        with self.assertRaises(ValueError):
            tracker.update(straight().astype(np.uint16))
        with self.assertRaises(ValueError):
            tracker.update_mask(np.zeros((5, 5, 3), np.uint8))
        with self.assertRaises(ValueError):
            tracker.update_mask(np.zeros((0, 0), bool))

    def test_comparison_reports_reversals_and_gaps(self):
        line = np.array([[1., 2.], [2., 2.], [3., 2.]])
        points = np.stack([line, line[::-1], np.full_like(line, np.nan)])
        errors = compare(points, np.stack([line] * 3))
        np.testing.assert_array_equal(errors["shape_px"], [0., 0., np.nan])
        np.testing.assert_array_equal(errors["reversed"], [False, True, False])
        self.assertGreater(errors["direct_px"][1], 0)


if __name__ == "__main__":
    unittest.main()
