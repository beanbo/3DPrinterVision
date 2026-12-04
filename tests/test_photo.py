import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.photo import _outside_occlusion, _pale_strand
from printervision.pipeline import Analyzer


class StationaryPhotoTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        # A fixed chamber with distinct rail/panel details at both sides.
        rng = np.random.default_rng(42)
        texture = Image.fromarray(rng.integers(30, 106, (45, 80), dtype=np.uint8))
        chamber = texture.resize((640, 360), Image.Resampling.BILINEAR).convert("RGB")
        pen = ImageDraw.Draw(chamber)
        pen.line((0, 40, 639, 48), fill=(154, 151, 148), width=7)
        pen.line((0, 74, 639, 82), fill=(113, 90, 75), width=5)

        entries = []
        for name, back, front, height in (("upper", 148, 308, 4), ("parked", 235, 380, 80)):
            image = chamber.copy()
            outline = [(19, back+34), (310, back), (610, back+34), (490, front-15),
                       (270, front+22), (66, front)]
            surface = Image.new("1", image.size)
            ImageDraw.Draw(surface).polygon(outline, fill=1)
            y, x = np.indices((360, 640))
            tone = (63 + (y-back)*0.15 + (x//25) % 4 + rng.normal(0, 2, (360, 640))).clip(0, 255)
            image.paste(Image.fromarray(tone.astype(np.uint8)).convert("RGB"), mask=surface.convert("L"))
            ImageDraw.Draw(image).line(outline + [outline[0]], fill=(122, 123, 123), width=2)
            image.save(self.folder / (name+".png"))
            entries.append({"file": name+".png", "polygon": outline, "z_range": [height-1,height+1]})
        self.parked = image
        self.polygon = outline
        (self.folder/"refs.json").write_text(json.dumps(entries), encoding="utf-8")
        self.idle = {"connected": True, "last_message_age": 0, "status": 1, "status_name": "Idle",
                     "native_state": "complete", "light": 1, "head": {"x": 52, "y": 264, "z": 80}}

    @staticmethod
    def observe(model, image, minute=0, printer=None):
        row = {"minute": minute, "time": f"2026-12-01T10:{minute:02}:00+03:00"}
        if printer is None:
            row["kind"] = "completion_photo"
        else:
            row["printer"] = printer
        return model.observe(row, image)["detectors"]

    def test_partial_views_can_locate_a_tall_part_without_granting_clearance(self):
        model = Analyzer(self.folder, 100)
        part = self.parked.copy()
        ImageDraw.Draw(part).rectangle((130, 177, 506, 357), fill=(201, 202, 205))
        for state in (None, self.idle):
            with self.subTest(state=state):
                result = self.observe(model, part, printer=state)
                self.assertEqual(result["occupancy"]["status"], "candidate", result)
                self.assertTrue(any(x0 <= 306 <= x1 and y0 <= 292 <= y1
                                    for x0,y0,x1,y1 in result["occupancy"]["evidence"]["regions"]))
                self.assertEqual(result["detachment"]["status"], "unavailable")
                for minute in (1, 2):
                    self.assertEqual(self.observe(model, self.parked, minute, state)["occupancy"]["status"],
                                     "unavailable")

    def test_an_extra_patterned_sheet_is_used_only_for_positive_evidence(self):
        patterned = self.parked.copy()
        pen = ImageDraw.Draw(patterned)
        for x in range(98, 516, 29):
            for y in range(269, 334, 20):
                pen.polygon([(x,y), (x+13,y+3), (x+5,y+12)], fill=(185, 90, 120))
        patterned.save(self.folder/"pattern.png")
        # Appearance samples cannot certify an empty plate, even if a configuration
        # includes a spurious clearance flag.
        (self.folder/"photo-surfaces.json").write_text(json.dumps([
            {"file":"pattern.png", "polygon":self.polygon, "full_bed":True}]), encoding="utf-8")
        model = Analyzer(self.folder, 100)
        self.assertEqual(len(model.bed.references), 2)
        self.assertFalse(model.bed.photo_surfaces[0].full_bed)
        for minute in (0,1):
            self.assertEqual(self.observe(model, patterned, minute)["occupancy"]["status"], "unavailable")
            self.assertEqual(self.observe(model, patterned, minute, self.idle)["occupancy"]["status"], "unavailable")
        colored = patterned.copy()
        ImageDraw.Draw(colored).rectangle((275, 288, 377, 321), fill=(22, 185, 82))
        decision = self.observe(model, colored)["occupancy"]
        self.assertEqual(decision["status"], "candidate", decision)
        self.assertTrue(any(x0<=320<x1 and y0<=306<y1 for x0,y0,x1,y1 in decision["evidence"]["regions"]))
        json.dumps(decision, allow_nan=False)

    def test_only_the_obstruction_connected_to_the_camera_border_is_excluded(self):
        changed = np.zeros((180, 320), bool)
        changed[:138, 30:110] = True
        changed[104:165, 141:190] = True
        edges = np.zeros((90,160),bool)
        exterior = _outside_occlusion(changed,edges)
        self.assertTrue(exterior[96,72])
        self.assertFalse(exterior[122,170])

    def test_native_fine_extrusion_and_separate_bare_frame(self):
        model = Analyzer(self.folder, 100)
        (self.folder / "parked.png").unlink()  # The running analyzer holds its calibrated evidence.
        actual = self.parked.copy()
        ImageDraw.Draw(actual).line([(281, 291), (294, 294), (307, 287)], fill=(193, 103, 45), width=2)
        result = self.observe(model, actual)["occupancy"]
        self.assertEqual(result["status"], "candidate", result)
        self.assertTrue(any(x0 <= 293 < x1 and y0 <= 293 < y1
                            for x0,y0,x1,y1 in result["evidence"]["regions"]))
        self.assertEqual(self.observe(model, self.parked, 1)["occupancy"]["status"], "unavailable")

    def test_a_pale_strand_survives_short_gaps_and_random_points_do_not_match(self):
        mask = np.zeros((180, 320), bool)
        for y in range(70, 147):
            if y % 17 not in (0, 1, 2):
                mask[y, 95 + (y-70)//2] = True
        strength = mask.astype(np.int16) * 28
        count, (left, top, right, bottom) = _pale_strand(mask, strength)
        self.assertGreater(count, 40)
        self.assertTrue(left <= 112 < right and top <= 104 < bottom)
        random_noise = np.random.default_rng(42).random(mask.shape) < 0.003
        self.assertIsNone(_pale_strand(random_noise, random_noise.astype(np.int16) * 28))
