import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.clearance import _sensor_levels
from printervision.deposit import measured_deposits, retained_deposits
from printervision.occupancy import BedModel, _align, _frame
from printervision.plate_alignment import align_plate
from printervision.print_material import _half, _texture_detail


class DepositTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        path = Path(scratch.name)
        polygon = [(18, 245), (310, 144), (614, 216), (441, 340), (48, 340)]
        mask = Image.new("1", (640, 360))
        ImageDraw.Draw(mask).polygon(polygon, fill=1)
        rng = np.random.default_rng(99)
        y, x = np.indices((360, 640))
        sheet = rng.integers(61, 110, (360, 640))
        light = np.where(mask, sheet, 26 + 30*((x//15 + y//13) % 2)).astype(np.uint8)
        self.empty = Image.fromarray(light).convert("RGB")
        pen = ImageDraw.Draw(self.empty)
        pen.rectangle((141, 242, 151, 278), fill=(201, 202, 202))
        pen.polygon([(318, 221), (341, 215), (327, 233)], fill=(108, 61, 93))
        self.empty.save(path/"sheet.png")
        Image.fromarray(np.uint8(np.array(self.empty)+3)).save(path/"visit.png")
        (path/"refs.json").write_text(json.dumps([{"file": "sheet.png", "polygon": polygon,
            "inspection_pose": [50, 260, 0.5], "full_bed": True, "empty_chroma_samples": ["visit.png"]}]))
        self.model = BedModel(path)
        self.reference, self.bare = self.model.bare_sheets[0]

    def measure(self, image):
        detail = _texture_detail(_half(_sensor_levels(image)[:, :, 0]))
        aligned = align_plate(self.reference, _align(_frame(image), self.reference), detail)
        self.assertIsNotNone(aligned)
        regions, _, _ = measured_deposits(aligned.rectify(image), self.reference, self.bare, aligned)
        return [aligned.camera_box(box, image.size) for box in regions]

    def test_coloured_and_neutral_deposits_next_to_the_sheet_legend(self):
        for colour in ((154, 87, 50), (41, 96, 145), (192, 192, 192), (26, 26, 26)):
            with self.subTest(colour=colour):
                image = self.empty.copy()
                ImageDraw.Draw(image).polygon([(152, 250), (157, 248), (166, 266), (160, 268)], fill=colour)
                boxes = self.measure(image)
                self.assertTrue(any(x <= 159 < right and y <= 258 < bottom for x, y, right, bottom in boxes), boxes)

    def test_printed_marking_texture_preserving_tint_and_shadow(self):
        self.assertEqual(self.measure(self.empty), [])
        for tint in ("colour", "shadow", "clipped"):
            pixels = np.array(self.empty)
            part = pixels[243:269, 158:187].astype(np.int16)
            if tint == "colour":
                part += np.array([43, -15, -20])
            elif tint == "shadow":
                part = part//2
            else:
                part = part//16
            pixels[243:269, 158:187] = part.clip(0, 255)
            with self.subTest(tint=tint):
                self.assertEqual(self.measure(Image.fromarray(pixels)), [])

    def test_retention_needs_all_old_deposits_at_the_same_position_and_colour(self):
        def capture(offset=0, colour=(154, 87, 50), second=True):
            image = self.empty.copy()
            pen = ImageDraw.Draw(image)
            pen.polygon([(153+offset, 249), (159+offset, 247), (169+offset, 267), (163+offset, 270)], fill=colour)
            if second:
                pen.rectangle((263, 219, 276, 227), fill=(40, 100, 160))
            found, view = self.model._check_deposits(_frame(image), image, {"status": "unavailable"}, None, "test")
            self.assertEqual(found["status"], "candidate")
            self.assertFalse(view.evidence["full_bed"])
            return image, view

        before, old = capture()
        self.assertEqual(len(old.evidence["regions"]), 2)
        same, view = capture()
        self.assertEqual(retained_deposits(before, same, old, view)["status"], "clear")
        for change in ({"offset": 14}, {"colour": (34, 96, 158)}, {"second": False}):
            with self.subTest(change=change):
                image, view = capture(**change)
                self.assertIsNone(retained_deposits(before, image, old, view))


if __name__ == "__main__":
    unittest.main()
