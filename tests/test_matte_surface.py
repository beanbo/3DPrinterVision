import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from printervision.clearance import _sensor_levels
from printervision.matte_surface import broad_matte_region
from printervision.occupancy import BedModel, _frame
from printervision.photo import _match_chamber
from printervision.plate_alignment import align_plate, parked_material
from printervision.print_material import _half, _texture_detail


class MatteSurfaceTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        path = Path(scratch.name)
        polygon = [(18, 251), (305, 164), (617, 230), (609, 359), (24, 359)]
        plate = Image.new("1", (640, 360))
        ImageDraw.Draw(plate).polygon(polygon, fill=1)
        rng = np.random.default_rng(42)
        y, x = np.indices((360, 640))
        cabinet = 57 + 51*((x//21 + y//13) % 2)
        grains = rng.integers(43, 112, (360, 640))
        self.empty = Image.fromarray(np.where(plate, grains, cabinet).astype(np.uint8)).convert("RGB")
        self.empty.save(path/"empty.png")
        (path/"refs.json").write_text(json.dumps([{"file": "empty.png", "polygon": polygon}]))
        self.model = BedModel(path)
        self.ref = self.model.references[0]

    def test_broad_part_needs_calibrated_grain_and_two_visible_boundaries(self):
        solid = self.empty.copy()
        ImageDraw.Draw(solid).polygon([(182, 232), (437, 239), (393, 359), (224, 359)], fill=(110, 110, 111))
        chamber = _match_chamber(_frame(solid), self.ref)
        self.assertIsNotNone(chamber)
        count, (left, top, right, bottom), bands, _ = broad_matte_region(solid, [chamber])
        self.assertGreater(count, 450)
        self.assertGreaterEqual(bands, 4)
        self.assertTrue(left < 154 < right and top < 149 < bottom)
        single_edge = self.empty.copy()
        ImageDraw.Draw(single_edge).rectangle((207, 220, 639, 359), fill=(110, 110, 111))
        shadow = np.array(self.empty)
        shadow[235:, 162:431] //= 2
        for empty in (self.empty, Image.fromarray(shadow), self.empty.filter(ImageFilter.GaussianBlur(3)), single_edge):
            with self.subTest():
                self.assertIsNone(broad_matte_region(empty, [chamber]))
        self.assertIsNone(broad_matte_region(solid, []))

        # A smooth motif that was already on the calibrated bare sheet has the
        # same apparent outline and flanks as the opaque part.
        solid.save(self.model.calibration_dir/"empty.png")
        patterned = BedModel(self.model.calibration_dir).references[0]
        self.assertIsNone(broad_matte_region(solid, [_match_chamber(_frame(solid), patterned, cabinet=True)]))

    def test_aligned_cropped_part_and_cast_shadow(self):
        solid = self.empty.copy()
        ImageDraw.Draw(solid).rectangle((232, 316, 274, 359), fill=(29, 29, 29))
        shadow = np.array(self.empty)
        shadow[316:, 232:275] //= 2
        def recheck(image):
            frame = _frame(image)
            detail = _texture_detail(_half(_sensor_levels(image)[:, :, 0]))
            fit = (1, 0, 0, 1)
            alignment = align_plate(self.ref, fit, detail)
            self.assertIsNotNone(alignment)
            _, measured = self.model._compare(frame, image.size, self.ref, fit)
            return parked_material(frame, self.ref, alignment, measured, measured, image.size, "test", detail)
        observation, view = recheck(solid)
        self.assertEqual(observation["status"], "candidate")
        self.assertEqual(observation["evidence"]["signal"], "registered material")
        self.assertTrue(any(x < 253 < right and y < 332 < bottom
                            for x, y, right, bottom in view.evidence["regions"]))
        self.assertIsNone(recheck(Image.fromarray(shadow)))
        self.assertIsNone(recheck(self.empty))


if __name__ == "__main__":
    unittest.main()
