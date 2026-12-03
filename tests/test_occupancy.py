import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from printervision.pipeline import Analyzer
from printervision import occupancy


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

    def test_surveyed_view_requires_the_measured_head_position_and_homed_axes(self):
        analyzer = self.analyzer(full_bed=True, inspection_pose=[0, 0, 12])
        self.assertEqual(self.observe(analyzer, 0, self.empty, homed_axes="xyz")["status"], "unavailable")
        self.assertEqual(self.observe(analyzer, 1, self.empty, homed_axes="xyz")["status"], "clear")
        for minute, args in enumerate(({"homed_axes": ""}, {"homed_axes": "xy"}, {"homed_axes": "xyz",
                                     "head": {"x": 4, "y": 0, "z": 12}}), 2):
            self.assertEqual(self.observe(analyzer, minute, self.empty, **args)["status"], "unavailable")

    def test_verified_pei_colour_samples_only_explain_variation_at_the_observed_pixels(self):
        pixels = np.array(self.empty, dtype=np.int16)
        yy, xx = np.indices(pixels.shape[:2])
        patch = (yy > 195) & (yy < 251) & (xx > 240) & (xx < 352)
        phase = np.where((xx // 16 + yy // 16) % 2, 1, -1) * patch
        pixels[:, :, 2] += 18 * phase
        pixels[:, :, 0] -= 6 * phase
        second_empty = Image.fromarray(pixels.astype("uint8"))
        second_empty.save(self.root / "other-empty.png")
        observed = Image.fromarray((pixels + 1).astype("uint8"))
        pose = {"homed_axes": "xyz"}
        ordinary = self.analyzer(full_bed=True, inspection_pose=[0, 0, 12])
        self.observe(ordinary, 0, observed, **pose)
        self.assertNotEqual(self.observe(ordinary, 1, observed, **pose)["status"], "clear")
        calibrated = self.analyzer(full_bed=True, inspection_pose=[0, 0, 12],
                                   empty_chroma_samples=["other-empty.png"])
        self.observe(calibrated, 0, observed, **pose)
        self.assertEqual(self.observe(calibrated, 1, observed, **pose)["status"], "clear")
        # A new low-saturation, approximately isoluminant object in a different
        # region must still veto clearance even below the pigment candidate threshold.
        pixels[209:230, 171:195, 2] += 19
        pixels[209:230, 171:195, 0] -= 7
        new_change = Image.fromarray(pixels.astype("uint8"))
        for minute in (2, 3):
            self.assertNotEqual(self.observe(calibrated, minute, new_change, **pose)["status"], "clear")

    def test_chroma_sample_from_a_different_scene_is_rejected(self):
        Image.new("RGB", self.empty.size, "white").save(self.root / "wrong-view.png")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.analyzer(full_bed=True, inspection_pose=[0, 0, 12], empty_chroma_samples=["wrong-view.png"])

    def test_journal_still_can_show_pigment_at_a_visually_identified_parked_pose(self):
        model = self.analyzer(full_bed=True, z_range=[75, 85]).bed
        parts = self.empty.copy()
        ImageDraw.Draw(parts).rectangle((220, 184, 333, 224), fill=(185, 90, 34))
        # A busy plate can have a mediocre interior fit even with a well-matched rim.
        with patch.object(occupancy, "_align", return_value=(22.0, 0, 0, 0.82)):
            found = model.predict(parts)
            self.assertEqual(found["status"], "candidate", found)
            self.assertIn("pose_source", found["evidence"])
            self.assertEqual(model.predict(self.empty)["status"], "unavailable")
            ImageDraw.Draw(parts).rectangle((15, 40, 395, 142), fill=(170, 170, 170))
            self.assertEqual(model.predict(parts)["status"], "unavailable")
        with patch.object(occupancy, "_align", return_value=(22.0, 0, 0, 0.4)):
            self.assertEqual(model.predict(self.empty)["status"], "unavailable")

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
