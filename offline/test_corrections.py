"""Regression checks for previews, durable edits and NPZ row alignment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .corrections import Conflict, Recording
from .ir_pass import sample_line


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.path = root / "centerlines.npz"
        self.output = root / "manual"
        line = sample_line([(5, 10), (45, 10)])
        points = np.stack([line + i for i in range(7)])
        points[2] = np.nan
        self.names = [f"raw_{i}.tiff" for i in range(7)]
        np.savez(self.path, points=points, filenames=self.names, block_id=np.arange(7) + 31,
                 source=["IR", "WT", "missing", "IR", "IR", "IR", "WT"],
                 review=np.zeros(7, bool), extended=np.ones(7, bool))
        info = {"image_shape": [80, 100], "reference_length_px": 40}
        (root / "summary.json").write_text(json.dumps(info), encoding="utf-8")
        self.recording = self.open()

    def open(self):
        return Recording(self.path, self.path.parent, self.output)

    def edit(self, action, **params):
        return self.recording.change(dict(action=action, revision=self.recording.revision, **params))

    def test_preview_is_not_data(self):
        frame = self.recording.frame
        self.assertEqual(frame(2)["initial"], frame(1)["points"])
        self.assertFalse(self.recording.journal.exists())
        self.edit("delete", index=1, last=4)
        for i in [4, 2, 1, 3]:
            self.assertIsNone(frame(i)["points"])
            self.assertEqual(frame(i)["previous"], 0)
        self.assertEqual(self.recording.timeline()["missing"], [1, 2, 3, 4])
        self.edit("apply", index=2, previous=0)
        self.assertEqual(frame(2)["points"], frame(0)["points"])
        self.assertEqual(frame(4)["previous"], 2)
        self.edit("draw", index=3, points=[[1, 7], [26, 7], [51, 7]])
        self.assertEqual(frame(4)["initial"], frame(3)["points"])
        self.assertEqual(len(frame(3)["points"]), 100)
        self.assertTrue(np.isnan(self.recording.steps[4:6]).all())
        self.assertTrue(np.isfinite(self.recording.steps[3]))

    def test_empty_prefix_and_restart(self):
        with self.assertRaises(ValueError):
            self.edit("draw", index=0, points=[[0, 0], [0, 0]])
        self.recording = self.open()
        self.edit("delete", index=0, last=2)
        self.assertIsNone(self.recording.frame(2)["initial"])
        with self.assertRaises(ValueError):
            self.edit("apply", index=1, previous=None)
        self.edit("draw", index=0, points=[[10, 20], [45, 30]])
        self.recording = self.open()
        self.assertEqual(self.recording.frame(2)["previous"], 0)
        self.edit("undo")
        self.assertIsNone(self.recording.frame(0)["points"])
        self.edit("redo")
        self.assertEqual(self.recording.frame(0)["points"][0], [10, 20])
        self.edit("undo")
        self.edit("undo")
        self.assertEqual(self.recording.timeline()["missing"], [2])
        self.assertFalse(self.edit("flip", index=1)["canRedo"])

    def test_conflicts_and_export(self):
        other = self.open()
        self.edit("delete", index=2, last=4)
        with self.assertRaises(Conflict):
            other.change(dict(action="flip", index=1, revision=0))
        self.edit("apply", index=3, previous=1)
        self.recording.export(self.recording.revision)
        with np.load(self.path) as old, np.load(self.recording.target) as new:
            self.assertTrue(np.isfinite(old["points"][4]).all())
            self.assertEqual(new["filenames"].tolist(), self.names)
            np.testing.assert_array_equal(new["block_id"], old["block_id"])
            np.testing.assert_array_equal(new["points"][3], old["points"][1])
            self.assertEqual(np.flatnonzero(~new["valid"]).tolist(), [2, 4])
            self.assertTrue(np.isnan(new["points"][[2, 4]]).all())
            self.assertEqual(new["source"][2:5].tolist(), ["missing", "manual", "missing"])
            steps = np.linalg.norm(np.diff(new["points"], axis=0), axis=2).mean(axis=1)
            np.testing.assert_allclose(new["step_px"][1:], steps)
