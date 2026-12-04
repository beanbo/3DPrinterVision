import math
import random
import unittest

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from printervision.geometry import BedView
from printervision.spaghetti import _supported_region, detect_spaghetti, review_spaghetti_photo, search_windows


PRINTING = {"connected": True, "last_message_age": 1, "status": 2, "state": "printing",
            "head": {"z": 9}, "filename": "part.gcode"}


def _plate() -> Image.Image:
    noise = np.random.default_rng(1).integers(53, 70, (360, 640), dtype=np.uint8)
    return Image.fromarray(noise)


def _tangle() -> Image.Image:
    image = _plate()
    draw = ImageDraw.Draw(image)
    randomizer = random.Random(14)
    for _ in range(24):
        cx, cy = randomizer.randint(250, 355), randomizer.randint(208, 247)
        rx, ry = randomizer.randint(17, 44), randomizer.randint(9, 26)
        tilt = randomizer.uniform(-math.pi, math.pi)
        path = []
        for angle in np.arange(0, 2 * math.pi, 0.09):
            x, y = rx * math.cos(angle), ry * math.sin(angle)
            path.append((cx + x * math.cos(tilt) - y * math.sin(tilt), cy + x * math.sin(tilt) + y * math.cos(tilt)))
        draw.line(path, fill=127, width=2)
    return image


class SpaghettiTests(unittest.TestCase):
    photo_occupancy = {"status": "candidate", "evidence": {"reference": "empty.png",
                       "polygon": [(70, 178), (530, 178), (536, 300), (67, 305)],
                       "regions": [(181, 161, 415, 278)]}}

    def test_tangle_is_a_candidate(self):
        image = _tangle()
        result = detect_spaghetti(image, image, PRINTING, PRINTING)
        self.assertEqual(result["status"], "candidate")
        self.assertGreater(result["score"], 0.5)
        self.assertEqual(result["evidence"]["previous_score"], result["score"])

    def test_registered_tangle_above_the_nominal_search_area_needs_a_matching_lit_view(self):
        image = ImageChops.offset(_tangle(), 0, -70)
        pixels = np.asarray(image.resize((320, 180), Image.Resampling.BOX)) > 75
        polygon = [(171, 90), (445, 90), (445, 224), (171, 224)]
        view = BedView(image.size, {"polygon": polygon}, pixels, pixels,
                       np.zeros((*pixels.shape, 2)), ~pixels)
        state = {**PRINTING, "head": {"z": 90}, "light": 1}
        result = detect_spaghetti(image, image, state, state, (view, view))
        self.assertEqual(result["status"], "candidate", result)
        self.assertIn("previous_region", result["evidence"])
        for views, previous in (((None, view), state), ((view, None), state),
                                ((view, view), {**state, "light": 0})):
            with self.subTest(previous=previous, current_registered=views[0] is not None):
                self.assertEqual(detect_spaghetti(image, image, state, previous, views)["status"], "unavailable")
        blank = np.zeros_like(pixels)
        bare = BedView(image.size, {"polygon": polygon}, blank, blank, view.chroma, ~blank)
        self.assertEqual(detect_spaghetti(image, image, state, state, (bare, bare))["status"], "unavailable")

    def test_previous_local_support_can_be_weaker_than_the_global_peak(self):
        windows = {(x, 108): (score, {"region": [x, 108, x + 36, 144]})
                   for x, score in ((90, 1.0), (99, 0.9), (234, 0.72), (243, 0.68))}
        score, evidence = _supported_region(windows, 9, (243, 108))
        self.assertEqual(score, 0.72)
        self.assertEqual(evidence["region"][0], 234)

    def test_registered_windows_reach_the_last_row_and_column(self):
        roi = np.ones((70, 88), dtype=bool)
        covered = np.zeros_like(roi)
        for _, _, area, _ in search_windows(roi, registered=True):
            covered[area] = True
        self.assertTrue(covered.all())

    def test_coherent_print_geometry_is_clear(self):
        image = _plate()
        draw = ImageDraw.Draw(image)
        for y in range(202, 264, 8):
            draw.line((192, y, 418, y), fill=166, width=2)
        self.assertEqual(detect_spaghetti(image, None, PRINTING, None)["status"], "clear")
        for x in range(192, 420, 8):
            draw.line((x, 202, x, 263), fill=166, width=2)
        self.assertEqual(detect_spaghetti(image, None, PRINTING, None)["status"], "clear")

    def test_single_frame_or_previous_job_cannot_confirm_a_tangle(self):
        image = _tangle()
        for previous, printer in ((None, None), (_plate(), PRINTING),
                                  (image, {**PRINTING, "filename": "other.gcode"})):
            result = detect_spaghetti(image, previous, PRINTING, printer)
            self.assertEqual(result["status"], "unavailable")
            self.assertIn("frame_score", result["evidence"])

    def test_completion_photo_localizes_a_tangle_without_printer_telemetry(self):
        image = _tangle()
        found = review_spaghetti_photo(image, self.photo_occupancy)
        self.assertEqual(found["status"], "candidate", found)
        self.assertEqual(found["evidence"]["basis"], "single completion photo")
        self.assertEqual(found["evidence"]["image_size"], list(image.size))
        self.assertGreaterEqual(found["evidence"]["supporting_windows"], 2)
        x0, y0, x1, y1 = found["evidence"]["region_px"]
        self.assertTrue(190 <= (x0 + x1) / 2 <= 407 and 174 <= (y0 + y1) / 2 <= 275)
        self.assertEqual(detect_spaghetti(image, None, None, None)["status"], "unavailable")

    def test_known_sheet_texture_outside_measured_material_does_not_trigger_a_photo_alert(self):
        image = _tangle()
        material = np.zeros((180, 320), bool)
        material[125:141, 65:82] = True
        view = BedView(image.size, self.photo_occupancy["evidence"], material, material,
                       np.zeros((*material.shape, 2)), ~material)
        decision = review_spaghetti_photo(image, self.photo_occupancy, view)
        self.assertEqual(decision["status"], "clear", decision)
        self.assertEqual(decision["evidence"]["view_source"], "registered plate")
        incorrect = {"status": "candidate", "evidence": {**self.photo_occupancy["evidence"], "reference": "other.png"}}
        self.assertEqual(review_spaghetti_photo(image, incorrect, view)["status"], "unavailable")

    def test_ridges_on_a_solid_part_do_not_imply_loose_strands(self):
        image = _tangle().convert("RGB")
        # Preserve the irregular relief, while removing the exposed bed between its ridges.
        ink = np.asarray(image).copy()
        face = ink[156:285, 177:416].astype(np.int16)
        face += np.array([75, 35, 18], dtype=np.int16)
        ink[156:285, 177:416] = np.clip(face, 0, 255).astype(np.uint8)
        result = review_spaghetti_photo(Image.fromarray(ink), self.photo_occupancy)
        self.assertEqual(result["status"], "clear", result)

    def test_completion_photo_abstains_without_visible_registered_background(self):
        image = _tangle()
        self.assertEqual(review_spaghetti_photo(image, {"status": "unavailable"})["status"], "unavailable")
        geometry = {**self.photo_occupancy["evidence"], "regions": [[0, 0, 640, 360]]}
        self.assertEqual(review_spaghetti_photo(image, {"status": "candidate", "evidence": geometry})["status"],
                         "unavailable")

    def test_unusable_inputs_abstain(self):
        image = _tangle()
        for printer in (None, {**PRINTING, "status": 1}, {**PRINTING, "last_message_age": 20},
                        {**PRINTING, "head": {"z": 140}}):
            with self.subTest(printer=printer):
                result = detect_spaghetti(image, None, printer, None)
                self.assertEqual(result["status"], "unavailable")
                self.assertIsNone(result["score"])
        dark = Image.new("L", (640, 360), 5)
        self.assertEqual(detect_spaghetti(dark, None, PRINTING, None)["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
