import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.occupancy import BedModel, _frame
from printervision.pipeline import Analyzer
from printervision.print_material import (
    _coating_repeats, _texture_detail, continuing_matte_face, explained_regions, plausible_coating_grain,
    visible_print_material,
)


class ActiveMaterialTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.polygon = [(28, 207), (132, 156), (467, 156), (606, 196), (487, 336), (46, 336)]
        mask = Image.new("1", (640, 360))
        ImageDraw.Draw(mask).polygon(self.polygon, fill=1)
        grain = np.random.default_rng(726).integers(-24, 25, (360, 640))
        levels = np.where(np.asarray(mask), 72 + grain, 23).astype(np.uint8)
        self.empty = Image.fromarray(levels).convert("RGB")
        # A printed motif and its edges belong to the measured empty reference.
        draw = ImageDraw.Draw(self.empty)
        draw.polygon(((342, 241), (382, 228), (365, 256)), fill=(119, 111, 73))
        self.empty.save(self.root / "sheet.png")
        (self.root / "refs.json").write_text(json.dumps([{"file": "sheet.png", "polygon": self.polygon}]))
        self.model = BedModel(self.root)
        self.reference = self.model.references[0]
        self.printer = {"connected": True, "last_message_age": 1, "status": 2, "native_state": "printing",
                        "filename": "actual.gcode", "uuid": "instance", "current_layer": 4, "light": 1,
                        "head": {"x": 131, "y": 123, "z": 4}}

    def geometry(self, image):
        return self.model._compare(_frame(image), image.size, self.reference, (2.0, 0, 0, 1.0))[1]

    def fin(self, dim=False):
        image = self.empty.copy()
        draw = ImageDraw.Draw(image)
        draw.polygon(((215, 187), (233, 190), (274, 227), (298, 239), (284, 245), (222, 222)),
                     fill=(31, 31, 31) if dim else (43, 43, 43))
        draw.line(((220, 187), (233, 190), (255, 213), (274, 227), (295, 238)),
                  fill=(74, 74, 74) if dim else (151, 151, 151), width=5)
        return image

    def test_native_first_layer_colour_has_a_localized_positive_and_does_not_certify_an_empty_plate(self):
        image = self.empty.copy()
        ImageDraw.Draw(image).line(((252, 206), (274, 208)), fill=(123, 92, 75), width=4)
        analyzer = Analyzer(self.root, 100)
        def observe(n, im):
            return analyzer.observe({"minute": n, "time": f"2026-12-04T10:0{n}:00+03:00",
                                     "printer": self.printer}, im)["detectors"]["occupancy"]
        self.assertEqual(observe(0, self.empty)["status"], "unavailable")
        result = observe(1, image)
        self.assertEqual(result["status"], "candidate", result)
        self.assertTrue(any(x < 275 and r > 251 and y < 209 and b > 205 for x, y, r, b in result["evidence"]["regions"]))
        self.assertEqual(observe(2, self.empty)["status"], "unavailable")

    def test_shaded_matte_contours_need_current_optical_evidence(self):
        previous = self.fin()
        decision, earlier = visible_print_material(previous, self.geometry(previous), self.reference)
        self.assertTrue(decision["evidence"]["matte_boxes"], decision)
        dim = self.fin(dim=True)
        result = continuing_matte_face(dim, previous, self.geometry(dim), earlier)
        self.assertIsNotNone(result)
        self.assertEqual(result[0]["evidence"]["signal"], "continuing matte face")
        self.assertIsNone(continuing_matte_face(self.empty, previous, self.geometry(self.empty), earlier))

    def test_calibrated_coating_can_explain_its_own_motif_but_not_an_added_part(self):
        box = [[340, 226, 385, 259]]
        view = self.geometry(self.empty)
        self.assertTrue(explained_regions(self.empty, _frame(self.empty), view, self.reference, box))
        image = self.empty.copy()
        ImageDraw.Draw(image).rectangle((345, 229, 369, 252), fill=(24, 148, 79))
        self.assertFalse(explained_regions(image, _frame(image), self.geometry(image), self.reference, box))

    def test_previous_region_clipped_by_the_bottom_of_the_image(self):
        image = self.fin()
        earlier = self.geometry(image)
        edge = {**earlier.evidence, "signal": "local print material", "matte_face_regions": 1,
                "matte_boxes": [[281, 332, 371, 360]]}
        self.assertIsNone(continuing_matte_face(self.empty, image, self.geometry(self.empty), replace(earlier, evidence=edge)))

    def test_reflective_bands_need_matching_repetition_on_the_empty_sheet(self):
        y, x = np.indices((180, 320))
        wave = (x + 0.1*y) * (2*np.pi / 12)
        reference = _texture_detail(70 + 18*np.cos(wave))
        current = _texture_detail(78 + 38*np.cos(wave + 0.9))
        box = (136, 108, 143, 125)
        self.assertTrue(_coating_repeats(current, reference, box))
        self.assertFalse(_coating_repeats(current, np.zeros_like(reference), box))

    def test_a_secondary_solid_coloured_piece_does_not_match_the_coating_grain(self):
        image = self.empty.copy()
        box = [143, 228, 157, 238]
        ImageDraw.Draw(image).rectangle(box, fill=(104, 49, 124))
        self.assertFalse(plausible_coating_grain(image, box))


if __name__ == "__main__":
    unittest.main()
