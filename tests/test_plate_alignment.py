import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.clearance import _sensor_levels
from printervision.occupancy import BedModel, _frame
from printervision.pipeline import Analyzer
from printervision.plate_alignment import PlateAlignment, align_plate, explains_foreground, explains_trace, pale_regions
from printervision.print_material import _half, _texture_detail


class PlateAlignmentTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        path = Path(scratch.name)
        self.polygon = [(26, 201), (133, 153), (473, 153), (602, 191), (437, 334), (42, 334)]
        mask = Image.new("1", (640, 360))
        ImageDraw.Draw(mask).polygon(self.polygon, fill=1)
        rng = np.random.default_rng(1168)
        self.texture = rng.integers(43, 109, (360, 640), dtype=np.uint8)
        self.empty = Image.fromarray(np.where(mask, self.texture, 22).astype(np.uint8)).convert("RGB")
        pen = ImageDraw.Draw(self.empty)
        pen.polygon(((102, 284), (134, 291), (108, 302)), fill=(166, 164, 169))
        self.empty.save(path/"sheet.png")
        (path/"refs.json").write_text(json.dumps([{"file": "sheet.png", "polygon": self.polygon}]))
        self.bed = BedModel(path)
        self.ref = self.bed.references[0]
        identity = np.eye(3)
        self.identity = PlateAlignment(identity, identity, np.array(((54, 145), (150, 100), (210, 135))), 0.1, 3)

    def geometry(self, im):
        return self.bed._compare(_frame(im), im.size, self.ref, (3.0, 0, 0, 0.9))[1]

    def test_two_dimensional_fit_uses_independent_plate_texture(self):
        # A change in the bed projection moves both pixel coordinates.
        actual = np.array(((1.00, 0.035, -1.5), (0.008, 1.035, -2.0), (0.0, 0.0, 1.0)))
        inverse = np.linalg.inv(actual)[:2].copy()
        inverse[:, 2] *= 2
        image = self.empty.transform(self.empty.size, Image.Transform.AFFINE, inverse.ravel(), Image.Resampling.BILINEAR)
        detail = _texture_detail(_half(_sensor_levels(image)[:, :, 0]))
        found = align_plate(self.ref, (4.0, 0, 3, 0.8), detail)
        self.assertIsNotNone(found)
        self.assertGreaterEqual(found.checks, 2)
        xy = np.array(((54, 130, 1), (149, 98, 1), (171, 146, 1)))
        np.testing.assert_allclose(xy @ found.forward[:2].T, xy @ actual[:2].T, atol=1.1)
        self.assertIsNone(align_plate(self.ref, (4.0, 0, 3, 0.8), np.zeros_like(detail)))

    def test_thin_pale_extrusion_survives_the_empty_sheet_check(self):
        changed = self.empty.copy()
        ImageDraw.Draw(changed).ellipse((283, 202, 305, 207), fill=(178, 181, 188))
        empty_view, changed_view = self.geometry(self.empty), self.geometry(changed)
        self.assertFalse(pale_regions(self.empty, self.ref, empty_view, self.identity))
        patches = pale_regions(changed, self.ref, changed_view, self.identity)
        self.assertTrue(patches)
        box = self.identity.camera_box(patches[0][1], changed.size)
        self.assertLessEqual(box[0], 290)
        self.assertGreaterEqual(box[2], 299)
        self.assertFalse(explains_trace(changed, self.identity, self.ref, [[281, 200, 307, 210]]))

    def test_completion_photos_recheck_the_candidate_without_granting_partial_clearance(self):
        image = self.empty.copy()
        ImageDraw.Draw(image).ellipse((283, 202, 305, 207), fill=(178, 181, 188))
        analyzer = Analyzer(self.bed.calibration_dir, 100)
        def observe(n, frame):
            return analyzer.observe({"minute": n, "kind": "completion_photo"}, frame)["detectors"]["occupancy"]
        self.assertEqual(observe(0, self.empty)["status"], "unavailable")
        observed = observe(1, image)
        self.assertEqual(observed["status"], "candidate", observed)
        self.assertTrue(any(x < 302 and right > 285 and y < 208 and bottom > 201
                            for x, y, right, bottom in observed["evidence"]["regions"]))
        self.assertEqual(observe(2, self.empty)["status"], "unavailable")
        self.assertEqual(observe(3, self.empty)["status"], "unavailable")

    def test_a_pale_feature_needs_observed_pixels_around_its_mapped_outline(self):
        image = self.empty.copy()
        ImageDraw.Draw(image).ellipse((269, 312, 292, 327), fill=(188, 188, 191))
        view = self.geometry(image)
        identity = PlateAlignment(np.eye(3), np.eye(3), np.array(((143, 160), (151, 152))), 0.1, 2)
        self.assertTrue(pale_regions(image, self.ref, view, identity))
        forward = np.eye(3)
        forward[1, 2] = 15
        clipped = PlateAlignment(forward, np.linalg.inv(forward), identity.anchors, 0.1, 2)
        self.assertFalse(pale_regions(image, self.ref, view, clipped))

    def test_matching_plate_symbol_and_a_real_strand_on_top(self):
        marked = [[97, 277, 139, 308]]
        self.assertTrue(explains_trace(self.empty, self.identity, self.ref, marked))
        changed = self.empty.copy()
        ImageDraw.Draw(changed).line(((101, 284), (134, 296)), fill=(31, 123, 194), width=3)
        self.assertFalse(explains_trace(changed, self.identity, self.ref, marked))

    def test_unmeasured_mask_edge_cannot_withdraw_a_real_nearby_object(self):
        # A conservative reference polygon can end inside the actual material.
        image = self.empty.copy()
        ImageDraw.Draw(image).rectangle((207, 308, 228, 323), fill=(18, 19, 20))
        view = self.geometry(image)
        view.foreground[154:162, 103:115] = True
        box = [[205, 306, 232, 326]]
        self.assertFalse(explains_foreground(self.identity, self.ref, _frame(image), view, view, box))


if __name__ == "__main__":
    unittest.main()
