import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from printervision.pipeline import Analyzer
from printervision import occupancy
from printervision.clearance import _above_nearby_rate, _exposed_levels, _persistent_samples, _weak_samples, inspection_sample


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

    def test_native_filament_blocks_clearance_and_removal_starts_a_new_pair(self):
        analyzer = self.analyzer(full_bed=True, inspection_pose=[0, 0, 12])
        strand = self.empty.copy()
        color = strand.getpixel((233, 200))
        ImageDraw.Draw(strand).line((220, 200, 264, 200), fill=tuple(value + 40 for value in color), width=1)
        sequence = ((self.empty, "unavailable"), (self.empty, "clear"),
                    (strand, "candidate"), (strand, "candidate"),
                    (self.empty, "unavailable"), (self.empty, "clear"))
        for minute, (image, expected) in enumerate(sequence):
            decision = self.observe(analyzer, minute, image, homed_axes="xyz")
            self.assertEqual(decision["status"], expected, (minute, decision))
            if expected == "candidate":
                native = decision["evidence"]["native_inspection"]
                left, top, right, bottom = native["region"]
                self.assertTrue(left <= 239 < right and top <= 200 < bottom)
                self.assertNotIn("empty_view", decision["evidence"])
                self.assertGreaterEqual(native["strong_pixels"], 8)

    def test_reduced_camera_detail_invalidates_the_previous_full_view(self):
        analyzer = self.analyzer(full_bed=True)
        reduced = self.empty.resize((320, 180), Image.Resampling.BOX)
        self.observe(analyzer, 0, self.empty)
        for minute in (1, 2):
            decision = self.observe(analyzer, minute, reduced)
            self.assertEqual(decision["status"], "unavailable")
            self.assertIn("less detail", decision["reason"])
            self.assertNotIn("empty_view", decision["evidence"])
        self.assertEqual(self.observe(analyzer, 3, self.empty)["status"], "unavailable")
        self.assertEqual(self.observe(analyzer, 4, self.empty)["status"], "clear")

    def test_fragmented_residue_after_clear_is_localized_and_removal_resets_the_pair(self):
        analyzer = self.analyzer(full_bed=True)
        residue = self.empty.copy()
        ink = tuple(v + 56 for v in residue.getpixel((235, 223)))
        for x, y in ((221, 213), (228, 216), (236, 219), (242, 221)):
            ImageDraw.Draw(residue).rectangle((x, y, x + 1, y + 1), fill=ink)
        statuses = [self.observe(analyzer, minute, image)["status"] for minute, image in
                    enumerate((self.empty, self.empty, residue, residue, self.empty, self.empty))]
        self.assertEqual(statuses, ["unavailable", "clear", "candidate", "candidate", "unavailable", "clear"])

    def test_a_weak_native_change_requires_the_same_pose_and_job_to_confirm(self):
        changed = self.empty.copy()
        ink = tuple(v + 36 for v in changed.getpixel((235, 223)))
        ImageDraw.Draw(changed).rectangle((221, 213, 222, 214), fill=ink)
        for minute, fields, expected in ((1, {}, "candidate"), (2, {}, "unavailable"),
                                         (1, {"filename": "other.gcode"}, "unavailable"),
                                         (1, {"head": {"x": 5, "y": 0, "z": 12}}, "unavailable")):
            with self.subTest(minute=minute, fields=fields):
                analyzer = self.analyzer(full_bed=True)
                self.assertEqual(self.observe(analyzer, 0, changed)["status"], "unavailable")
                decision = self.observe(analyzer, minute, changed, **fields)
                self.assertEqual(decision["status"], expected, decision)
                if expected == "candidate":
                    self.assertTrue(decision["evidence"]["native_inspection"]["confirmed_in_previous"])
                self.assertNotIn("empty_view", decision["evidence"])

    def test_subpixel_plate_registration_preserves_the_strand_and_the_clean_pair(self):
        surface = Image.new("1", self.empty.size)
        ImageDraw.Draw(surface).polygon(self.polygon, fill=1)
        pixels = np.array(self.empty, dtype=np.int16)
        grain = np.random.default_rng(413).normal(0, 16, pixels.shape[:2]).astype(np.int16)
        pixels += (grain * np.asarray(surface))[:, :, None]
        bare = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
        bare.save(self.root / "ref.png")
        residue = bare.copy()
        ImageDraw.Draw(residue).line((235, 205, 272, 210), fill=(160, 160, 160), width=2)
        analyzer = self.analyzer(full_bed=True)
        for minute, (image, expected) in enumerate(((bare, "unavailable"), (bare, "clear"),
                                                   (residue, "candidate"), (residue, "candidate"),
                                                   (bare, "unavailable"), (bare, "clear"))):
            shifted = image.transform(image.size, Image.Transform.AFFINE, (1, 0, -.55, 0, 1, .43),
                                      Image.Resampling.BILINEAR)
            decision = self.observe(analyzer, minute, shifted)
            self.assertEqual(decision["status"], expected, decision)
            dx, dy = decision["evidence"]["native_inspection"]["alignment_px"]
            self.assertAlmostEqual(dx, -.55, delta=.15)
            self.assertAlmostEqual(dy, .43, delta=.15)

    def test_scattered_weak_specks_require_repeated_pixels_and_residual_direction(self):
        readings = np.zeros((80, 120, 3), dtype=np.float32)
        region = np.ones(readings.shape[:2], dtype=bool)
        for x, y in ((27, 35), (34, 39), (41, 43), (46, 45)):
            readings[y:y + 2, x:x + 2, 0] = -1.26
        earlier = {"weak_samples": _weak_samples(readings, region)}
        actual = readings.copy()
        actual[35, 27, 0] = 0
        repeated = _persistent_samples(_weak_samples(actual, region), earlier, region.shape[1])
        self.assertIsNotNone(repeated)
        self.assertEqual(repeated[1], [0, -1])
        for changed in (-actual, np.roll(actual, 3, axis=1)):
            self.assertIsNone(_persistent_samples(_weak_samples(changed, region), earlier, region.shape[1]))

    def test_scattered_grain_throughout_the_same_band_is_not_a_localized_arrival(self):
        area = np.ones((100, 160), bool)
        central = np.zeros_like(area)
        central[44:48, 65:69] = True
        self.assertTrue(_above_nearby_rate(central, area, 68, 46))
        uniform = np.zeros_like(area)
        uniform[::5, ::5] = True
        self.assertFalse(_above_nearby_rate(uniform, area, 68, 46))

    def test_native_exposure_clips_rgb_channels_and_keeps_real_material_on_a_white_legend(self):
        original = np.array([[[250, 253, 252], [252, 223, 247], [82, 85, 82]]], np.float32)
        expected = Image.fromarray(np.rint(original * 1.08).clip(0, 255).astype(np.uint8))
        np.testing.assert_array_equal(_exposed_levels(original, 1.08, np.zeros(3)), inspection_sample(expected).levels)

        reference = self.empty.copy()
        ImageDraw.Draw(reference).rectangle((170, 214, 296, 235), fill=(248, 249, 253))
        reference.save(self.root / "ref.png")
        bright = Image.fromarray((np.asarray(reference, np.float32) * 1.045).clip(0, 255).astype(np.uint8))
        analyzer = self.analyzer(full_bed=True)
        self.assertNotEqual(self.observe(analyzer, 0, bright)["status"], "candidate")
        self.assertNotEqual(self.observe(analyzer, 1, bright)["status"], "candidate")
        with_chip = bright.copy()
        ImageDraw.Draw(with_chip).rectangle((233, 219, 240, 223), fill=(151, 145, 147))
        result = self.observe(analyzer, 2, with_chip)
        self.assertEqual(result["status"], "candidate", result)
        self.assertTrue(any(x0 <= 236 < x1 and y0 <= 221 < y1 for x0,y0,x1,y1 in result["evidence"]["regions"]))

    def test_only_nearby_matching_plate_grains_explain_weak_pigment(self):
        chroma = np.zeros((180, 320, 2), dtype=np.float32)
        chroma[100, 48] = (28, 18)
        reference = SimpleNamespace(frame=SimpleNamespace(chroma=chroma), mask=np.ones((180, 320), bool))
        pigment = np.ones(4, dtype=bool)
        occupancy._reject_pei_speckles(pigment, np.array([28, 28, 28, 45]), np.array([1, 1, 24, 1]),
                                       np.tile([28, 18], (4, 1)), 0, reference,
                                       np.full(4, 100), np.array([50, 54, 50, 50]))
        self.assertEqual(pigment.tolist(), [False, True, True, True])

    def test_thin_trace_requires_new_pixels_and_a_continuous_job(self):
        colour = (130, 90, 68)
        footprint, trace = self.empty.copy(), self.empty.copy()
        ImageDraw.Draw(footprint).rectangle((220, 163, 251, 190), fill=colour)
        ImageDraw.Draw(trace).rectangle((226, 174, 235, 180), fill=colour)
        state = {"status": 2, "status_name": "Printing", "state": "printing", "uuid": "job-a", "current_layer": 3}
        for minute, image, change, expected in (
                (1, trace, {}, "candidate"), (1, self.empty, {}, "unavailable"),
                (2, trace, {}, "unavailable"), (1, trace, {"uuid": "job-b"}, "unavailable"),
                (1, trace, {"light": 0}, "unavailable"), (1, trace, {"head": None}, "unavailable")):
            with self.subTest(minute=minute, change=change, expected=expected):
                analyzer = self.analyzer(full_bed=False)
                self.assertEqual(self.observe(analyzer, 0, footprint, **state)["status"], "candidate")
                result = self.observe(analyzer, minute, image, **{**state, **change})
                self.assertEqual(result["status"], expected, result)
                if expected == "candidate":
                    self.assertEqual(result["evidence"]["signal"], "continuing pigment")
                    self.assertTrue(any(x0 <= 231 < x1 and y0 <= 177 < y1
                                        for x0, y0, x1, y1 in result["evidence"]["regions"]))

    def test_suppressing_weak_pigment_cannot_certify_a_connected_patch_as_clear(self):
        y, x = np.indices((360, 640))
        base = np.asarray(self.empty, dtype=np.int16)
        patch = (x >= 220) & (x < 274) & (y >= 190) & (y < 244)
        grains = patch & ((x // 6) % 2 == 0)
        pixels = base.copy()
        pixels[:, :, 2] += 27 * grains
        pixels[:, :, 0] -= 9 * grains
        Image.fromarray(pixels.astype("uint8")).save(self.root / "ref.png")
        # An alternative empty visit explains the colour at individual pixels.
        # Joining those grains into one new patch still has to veto clearance.
        joined = (x >= 228) & (x < 255) & (y >= 199) & (y < 227)
        pixels[:, :, 2][joined] = base[:, :, 2][joined] + 27
        pixels[:, :, 0][joined] = base[:, :, 0][joined] - 9
        changed = Image.fromarray(pixels.astype("uint8"))
        changed.save(self.root / "extra.png")
        analyzer = self.analyzer(full_bed=True, inspection_pose=[0, 0, 12], empty_chroma_samples=["extra.png"])
        for minute in (0, 1):
            result = self.observe(analyzer, minute, changed, homed_axes="xyz")
            self.assertEqual(result["status"], "unavailable")
            self.assertIn("Unresolved pigment", result["reason"])

    def test_registered_comparison_reaches_the_rear_footprint_at_high_z(self):
        analyzer = self.analyzer(full_bed=False, z_range=[0, 160])
        part = self.empty.copy()
        ImageDraw.Draw(part).rectangle((225, 161, 311, 185), fill=(187, 89, 49))
        state = {**self.idle, "status": 2, "status_name": "Printing", "state": "printing",
                 "uuid": "job-a", "current_layer": 92, "head": {"x": 20, "y": 45, "z": 80}}
        observations = []
        for minute, image in enumerate((part, part, self.empty)):
            row = {"minute": minute, "time": f"2026-12-01T10:0{minute}:00+03:00", "printer": state}
            observations.append(analyzer.observe(row, image)["detectors"])
        self.assertEqual(observations[0]["detachment"]["status"], "unavailable")
        self.assertEqual(observations[1]["detachment"]["status"], "clear")
        self.assertEqual(observations[1]["spaghetti"]["status"], "clear")
        loss = observations[2]["detachment"]
        self.assertEqual(loss["status"], "candidate", loss)
        self.assertEqual(loss["evidence"]["view_source"], "registered plate")
        x0, y0, x1, y1 = loss["evidence"]["from_box"]
        self.assertTrue(x0 <= 268 < x1 and y0 <= 173 < y1)
        self.assertGreaterEqual(loss["evidence"]["returned_pixels"], 45)
        json.dumps(loss, allow_nan=False)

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
