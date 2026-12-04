import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.geometry import BedView
from printervision.illumination import _opaque_dark_core, remove_lighting_regions
from printervision.occupancy import BedModel, _frame
from printervision.pipeline import Analyzer


class IlluminationTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name)
        polygon = [(19, 229), (305, 146), (609, 210), (468, 338), (41, 338)]
        mask = Image.new("1", (640, 360))
        ImageDraw.Draw(mask).polygon(polygon, fill=1)
        rng = np.random.default_rng(216)
        y, x = np.indices((360, 640))
        broad = rng.integers(-19, 20, (90, 160)).repeat(4, 0).repeat(4, 1)
        plate = 94 + broad + rng.integers(-21, 22, (360, 640))
        tone = np.where(mask, plate, 40 + 29*((x//21 + y//13) % 2))
        self.pixels = np.repeat(tone[:, :, None], 3, 2) + rng.integers(-7, 8, (360, 640, 3))
        self.empty = Image.fromarray(self.pixels.astype(np.uint8))
        self.empty.save(self.path/"plate.png")
        for i in (1, 2):
            visit = self.pixels+i+rng.integers(-2, 3, self.pixels.shape)
            Image.fromarray(visit.astype(np.uint8)).save(self.path/f"visit{i}.png")
        ordinary = {"file": "plate.png", "polygon": polygon}
        (self.path/"refs.json").write_text(json.dumps([ordinary]))
        self.group = {**ordinary, "empty_visits": ["visit1.png", "visit2.png"]}
        self.config = self.path/"appearance-views.json"
        self.config.write_text(json.dumps([self.group]))
        self.model = BedModel(self.path)

    def images(self, tint=False):
        y, x = np.indices(self.pixels.shape[:2])
        feather = ((1-((x-254)/32)**2-((y-251)/15)**2)/0.42).clip(0, 1)[:, :, None]
        if tint:
            shaded = self.pixels + feather*np.array([-14, 4, 34])
        else:
            shaded = self.pixels*(1-0.69*feather)
        return Image.fromarray(shaded.clip(0, 255).astype(np.uint8))

    def test_texture_validates_brightness_and_tint_but_preserves_a_part(self):
        occupied = {"status": "candidate", "score": 0.1, "evidence": {
            "signal": "localized material", "regions": [[223, 236, 286, 267]]}}
        for tint in (False, True):
            image = self.images(tint)
            result, _ = self.model._check_deposits(_frame(image), image, occupied, None, "test")
            self.assertEqual(result["status"], "unavailable", result)
            self.assertGreaterEqual(result["evidence"]["illumination_regions"][0]["empty_visits"], 2)
            ImageDraw.Draw(image).rectangle((247, 244, 263, 258), fill=(164, 83, 39))
            found = self.model.predict(image)
            self.assertEqual(found["status"], "candidate", found)
            self.assertTrue(any(x < 258 and right > 248 and y < 256 and bottom > 246
                                for x, y, right, bottom in found["evidence"]["regions"]))

    def test_appearance_visits_never_certify_the_whole_plate(self):
        self.assertFalse(any(r.full_bed for r in self.model.references))
        analyzer = Analyzer(self.path, 100)
        for n in (1, 2):
            row = {"minute": n, "time": f"2026-12-04T10:0{n}:00+03:00", "printer": {
                "connected": True, "last_message_age": 0, "status_name": "Idle", "light": 1,
                "head": {"x": 50, "y": 260, "z": 4.7}, "homed_axes": "xyz", "filename": "complete"}}
            result = analyzer.observe(row, self.empty)["detectors"]["occupancy"]
            self.assertEqual(result["status"], "unavailable", result)
        (self.path/"duplicate.png").write_bytes((self.path/"visit2.png").read_bytes())
        self.config.write_text(json.dumps([{**self.group, "empty_visits": ["visit1.png", "visit2.png", "duplicate.png"]}]))
        with self.assertRaisesRegex(ValueError, "repeats"):
            BedModel(self.path)

    def test_partial_removal_preserves_overlapping_material_and_temporal_masks(self):
        foreground = np.zeros((180, 320), bool)
        foreground[100:115, 77:110] = True
        lit, genuine = [154, 200, 190, 230], [178, 200, 220, 230]
        details = {"regions": [lit, genuine], "signal": "local print material", "matte_boxes": [lit, genuine],
                   "matte_face_regions": 2, "material_pixels": int(foreground.sum())}
        view = BedView((640, 360), details, foreground, foreground.copy(), np.zeros((180, 320, 2)), ~foreground)
        result, new = remove_lighting_regions({"status": "candidate", "score": 0.1, "evidence": details},
            view, view.size, [genuine], [{"region": lit, "change": "brightness"}])
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["evidence"]["regions"], [genuine])
        self.assertEqual(new.evidence["matte_boxes"], [genuine])
        self.assertFalse(new.foreground[105, 80])
        self.assertFalse(new.exposed[105, 80])
        self.assertTrue(new.pigment[105, 92])
        self.assertGreater(result["score"], 0)
        self.assertLess(result["score"], 0.1)

    def test_a_dark_opaque_center_and_a_shadow_with_a_similar_outline(self):
        rng = np.random.default_rng(358)
        patch = rng.uniform(55, 116, (32, 38))
        empty = np.dstack((patch, 0.16*(patch-84), -0.10*(patch-84)))
        y, x = np.indices(patch.shape)
        amount = ((1-((x-19)/12)**2-((y-16)/8)**2)/0.42).clip(0, 1)[:, :, None]
        dark = empty*(1-amount) + np.array([23, 1, -1])*amount
        shadow = empty*(1-0.73*amount)
        core = np.ones(patch.shape, bool)
        noise = np.array([5, 5, 5])
        self.assertTrue(_opaque_dark_core(empty, dark, core, noise))
        self.assertFalse(_opaque_dark_core(empty, shadow, core, noise))


if __name__ == "__main__":
    unittest.main()
