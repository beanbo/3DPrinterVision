import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.pipeline import Analyzer


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.polygon = [(46, 203), (155, 151), (486, 151), (589, 188), (355, 310), (78, 315)]
        plate = Image.new("L", (640, 360))
        ImageDraw.Draw(plate).polygon(self.polygon, fill=1)
        y, x = np.indices((360, 640))
        surface = 75 + (x // 32) % 4 * 5 + y // 15
        pixels = np.where(np.asarray(plate), surface, 27 + (x // 80) % 2 * 5).astype("uint8")
        self.empty = Image.fromarray(pixels).convert("RGB")
        self.empty.save(self.root / "ref.png")
        self.idle = {"connected": True, "last_message_age": 0, "status_name": "Idle", "light": 1,
                     "head": {"x": 0, "y": 0, "z": 12}, "filename": "last.gcode"}

    def analyzer(self, **calibration):
        reference = {"file": "ref.png", "polygon": self.polygon, **calibration}
        (self.root / "refs.json").write_text(json.dumps([reference]), encoding="utf-8")
        return Analyzer(self.root, 100)

    def observe(self, analyzer, minute, image, **state):
        row = {"minute": minute, "time": f"2026-11-25T10:{minute:02}:00+03:00", "printer": {**self.idle, **state}}
        return analyzer.observe(row, image)["detectors"]["occupancy"]

    def test_two_fresh_full_views_and_reset_after_a_gap_or_object(self):
        analyzer = self.analyzer(full_bed=True)
        part = self.empty.copy()
        ImageDraw.Draw(part).rectangle((170, 155, 255, 175), fill=(31, 65, 156))
        for minute, image, expected in [(0, self.empty, "unavailable"), (1, self.empty, "clear"),
                                        (2, part, "candidate"), (3, self.empty, "unavailable"),
                                        (4, None, "unavailable"), (5, self.empty, "unavailable"),
                                        (7, self.empty, "unavailable"), (8, self.empty, "clear")]:
            with self.subTest(minute=minute):
                result = self.observe(analyzer, minute, image)
                self.assertEqual(result["status"], expected, result)

    def test_partial_and_legacy_calibrations_can_find_a_part_but_never_certify_clearance(self):
        for settings in ({}, {"full_bed": False}):
            analyzer = self.analyzer(**settings)
            part = self.empty.copy()
            ImageDraw.Draw(part).ellipse((70, 207, 89, 228), fill=(235, 32, 16))
            found = self.observe(analyzer, 0, part)
            self.assertEqual(found["status"], "candidate", found)
            self.assertTrue(any(x0 <= 80 <= x1 and y0 <= 217 <= y1
                                for x0, y0, x1, y1 in found["evidence"]["regions"]))
            for minute in (1, 2):
                self.assertEqual(self.observe(analyzer, minute, self.empty)["status"], "unavailable")

    def test_bad_light_telemetry_and_pose_cannot_confirm_a_previous_empty_view(self):
        for change in ({"connected": False}, {"last_message_age": 61}, {"light": 0}, {"state": "printing"},
                       {"head": None}, {"head": {"x": 10, "y": 0, "z": 12}}, {"filename": "other.gcode"}):
            with self.subTest(change=change):
                analyzer = self.analyzer(full_bed=True)
                self.observe(analyzer, 0, self.empty)
                self.assertEqual(self.observe(analyzer, 1, self.empty, **change)["status"], "unavailable")
        analyzer = self.analyzer(full_bed=True)
        self.observe(analyzer, 0, self.empty)
        night = Image.new("RGB", self.empty.size, (54, 35, 62))
        self.assertIn("light", self.observe(analyzer, 1, night)["reason"])
        self.assertEqual(self.observe(analyzer, 2, self.empty)["status"], "unavailable")

    def test_small_neutral_obstruction_cannot_disappear_into_a_full_bed_clear(self):
        analyzer = self.analyzer(full_bed=True)
        self.observe(analyzer, 0, self.empty)
        changed = self.empty.copy()
        ImageDraw.Draw(changed).rectangle((196, 184, 209, 195), fill=(200, 200, 200))
        for minute in (1, 2):
            self.assertNotEqual(self.observe(analyzer, minute, changed)["status"], "clear")

    def test_front_mark_movement_does_not_translate_the_far_edge_past_a_print(self):
        marked = self.empty.copy()
        ImageDraw.Draw(marked).polygon([(149, 302), (301, 274), (318, 278), (158, 310)], fill="white")
        marked.save(self.root / "ref.png")
        analyzer = self.analyzer(full_bed=False)
        # A lower bed moves 32 pixels at the near edge and 4 at the far edge.
        ys = np.arange(360)
        source_y = np.rint(151 + (ys - 155) / (1 + 28 / 164)).astype(int)
        lower = Image.fromarray(np.asarray(marked)[source_y.clip(0, 359)])
        ImageDraw.Draw(lower).rectangle((220, 159, 304, 177), fill=(27, 62, 155))
        found = self.observe(analyzer, 0, lower)
        self.assertEqual(found["status"], "candidate", found)
        evidence = found["evidence"]
        self.assertGreater(evidence["shift_px"], evidence["rear_shift_px"] + 8)
        self.assertTrue(any(x0 <= 260 <= x1 and y0 <= 169 <= y1 for x0, y0, x1, y1 in evidence["regions"]))
