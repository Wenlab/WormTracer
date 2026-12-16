"""Regression checks for routing, fixed IR context and whole-interval reversals."""

from types import SimpleNamespace
import unittest

import numpy as np

from .ir_pass import reasons_for, sample_line
from .orientation import orient
from .results import mask_coverage
from .tracing import Reference, runs


class OfflineTests(unittest.TestCase):
    def test_ir_gate(self):
        params = SimpleNamespace(anomaly_threshold=.99)
        quality = dict(is_abnormal=False, behavior_valid=True, reasons=[])
        result = SimpleNamespace(anomaly_score=.1, frame_quality=quality)
        line = sample_line([(12, 1), (20, 1), (20, 1), (32, 1)])
        np.testing.assert_allclose(line[:, 0], np.linspace(12, 32, 100))
        self.assertEqual(reasons_for(result, line, params), "")
        result.anomaly_score = .99
        self.assertEqual(reasons_for(result, line, params), "tracking")
        quality.update(is_abnormal=True, reasons=["hole"], behavior_valid=False)
        self.assertEqual(reasons_for(result, sample_line([]), params),
                         "hole|tracking|missing_line")

    def test_only_reliable_context(self):
        line = sample_line([(10, 20), (50, 20)])
        points = np.repeat(line[None], 7, axis=0)
        points[4, :, 0] *= .5
        data = dict(ir=points, reason=np.array(["", "", "hole", "hole", "", "", ""]),
                    status=np.array(["normal"] * 5 + ["partial", "normal"]),
                    edge=np.array([False, True, False, False, False, True, False]),
                    pixels=np.full(7, 320))
        ref = Reference.from_ir(data)
        self.assertEqual(ref.neighbors(2, 4), (0, 6))
        self.assertEqual(ref.neighbors(0, 2), (None, 6))
        self.assertEqual(ref.neighbors(4, 7), (0, None))
        np.testing.assert_array_equal(runs(data["reason"] != ""), [[2, 4]])

    def test_whole_line_alignment_before_vote(self):
        line = np.array([[50, 50], [70, 50], [90, 50]], float)
        points = np.stack([line[::-1], line, line[::-1], line])
        result, _, _, switches, votes = orient(points, (100, 100), 40, np.zeros(4, bool))
        np.testing.assert_array_equal(result, np.stack([line] * 4))
        self.assertEqual(votes[0]["last_nearer"], 4)
        self.assertFalse(switches.any())

    def test_return_from_fold_corrects_whole_suffix(self):
        left = np.array([[50, 50], [70, 50], [90, 50]], float)
        loop = np.array([[49, 50], [50, 70], [51, 50]], float)
        right = left - [40, 0]
        points = np.stack([left, left, left, loop, right, right])
        from_wt = np.array([False, False, False, True, False, False])
        result, extended, _, switches, _ = orient(points, (100, 100), 40, from_wt)
        self.assertEqual(switches.sum(), 1)
        self.assertTrue(switches[3:5].any())
        self.assertFalse(extended[3])
        np.testing.assert_array_equal(result[extended, 0], np.full((5, 2), 50))

    def test_border_and_packed_mask_coordinates(self):
        mask = np.zeros((2, 3, 5), np.uint8)
        mask[:, 1, 4] = 1
        lines = np.array([[[4, 1], [4, 1]], [[4, 1], [5, 1]]], float)
        coverage, outside = mask_coverage(lines, np.packbits(mask.reshape(2, -1), axis=1), (3, 5))
        np.testing.assert_array_equal(coverage, [1., .5])
        np.testing.assert_array_equal(outside, [False, True])


if __name__ == "__main__":
    unittest.main()
