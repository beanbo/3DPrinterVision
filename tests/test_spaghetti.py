import math
import random
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.spaghetti import detect_spaghetti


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
    def test_tangle_is_a_candidate(self):
        image = _tangle()
        result = detect_spaghetti(image, image, PRINTING, PRINTING)
        self.assertEqual(result["status"], "candidate")
        self.assertGreater(result["score"], 0.5)
        self.assertEqual(result["evidence"]["previous_score"], result["score"])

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
