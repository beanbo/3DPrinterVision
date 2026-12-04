import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from printervision.geometry import BedView
from printervision.occupancy import _frame
from printervision.photo import (
    ChamberMatch, _fine_trace, _match_chamber, _material_region, _outside_occlusion, _pale_strand,
    _same_local_pigment, _separate_obstruction,
)
from printervision.pipeline import Analyzer
from printervision.telemetry import comparable_idle_pose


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

    def test_fixed_cabinet_recognizes_two_coupons_with_a_different_upper_view(self):
        analyzer = Analyzer(self.folder, 100)
        cabinet = self.parked.copy()
        ImageDraw.Draw(cabinet).rectangle((0, 0, 639, 150), fill=(34, 33, 33))
        reference = next(r for r in analyzer.bed.references if r.name == "parked.png")
        self.assertIsNone(_match_chamber(_frame(cabinet), reference))
        self.assertIsNotNone(_match_chamber(_frame(cabinet), reference, cabinet=True))
        self.assertEqual(self.observe(analyzer, cabinet)["occupancy"]["status"], "unavailable")
        self.assertEqual(self.observe(analyzer, ImageOps.mirror(cabinet))["occupancy"]["status"], "unavailable")
        printed = cabinet.copy()
        draw = ImageDraw.Draw(printed)
        draw.rectangle((181, 290, 231, 309), fill=(205, 200, 170))
        draw.rectangle((260, 315, 309, 337), fill=(198, 196, 166))
        found = self.observe(analyzer, printed)["occupancy"]
        self.assertEqual(found["status"], "candidate", found)
        for x, y in ((204, 300), (282, 325)):
            self.assertTrue(any(x0 <= x < x1 and y0 <= y < y1 for x0,y0,x1,y1 in found["evidence"]["regions"]))

    def test_separate_material_at_an_obstruction_edge(self):
        model = Analyzer(self.folder, 100)
        hand = [(0, 0), (114, 0), (183, 106), (273, 174), (335, 210), (416, 250),
                (452, 283), (453, 300), (429, 315), (380, 325), (255, 335), (0, 318)]
        for has_part in (False, True):
            image = self.parked.copy()
            draw = ImageDraw.Draw(image)
            if has_part:
                draw.rounded_rectangle((421, 290, 493, 348), 6, fill=(122, 152, 174))
            draw.polygon(hand, fill=(172, 130, 113))
            found = self.observe(model, image)["occupancy"]
            if has_part:
                self.assertEqual(found["status"], "candidate", found)
                boxes = found["evidence"]["regions"]
                self.assertTrue(any(x0 <= 475 < x1 and y0 <= 321 < y1 and x1 - x0 <= 108
                                    for x0, y0, x1, y1 in boxes), boxes)
            else:
                self.assertEqual(found["status"], "unavailable", found)

    def test_cabinet_only_foreground_cannot_relabel_an_explained_sheet_marking(self):
        frame = _frame(self.parked)
        visible = np.ones(frame.tone.shape, bool)
        signal = np.zeros_like(visible)
        signal[135:145, 130:175] = True
        corroborating = np.zeros_like(signal)
        corroborating[135:137, 130:133] = True
        self.assertIsNone(_material_region(frame, visible, signal, 35, None, corroborating=corroborating))
        corroborating[139:145, 148:169] = True
        self.assertIsNotNone(_material_region(frame, visible, signal, 35, None, corroborating=corroborating))

    def test_idle_reference_requires_fresh_matching_job_pose_and_light(self):
        previous = {**self.idle, "filename": "one.gcode", "uuid": "instance-a"}
        self.assertTrue(comparable_idle_pose(previous, previous.copy()))
        for change in ({"head": None}, {"head": {"x": 51, "y": 264, "z": 80}}, {"filename": "other.gcode"},
                       {"uuid": "instance-b"}, {"last_message_age": 30}, {"light": 0},
                       {"native_state": "paused"}, {"status_name": "Printing"}):
            with self.subTest(change=change):
                self.assertFalse(comparable_idle_pose({**previous, **change}, previous))
        self.assertFalse(comparable_idle_pose(previous, None))

    def test_temporal_strand_requires_corresponding_current_colour_and_position(self):
        pigment = np.zeros((180, 320), bool)
        pigment[129:143, 125:153] = True
        chroma = np.zeros((180, 320, 2), np.float32)
        chroma[pigment] = (-25, 54)
        previous = BedView((640, 360), {}, pigment, pigment, chroma, ~pigment)
        selected = np.zeros((360, 640), bool)
        selected[270:272, 255:297] = True
        color = np.zeros((360, 640, 2), np.float32)
        color[selected] = (-13, 30)
        bounds = (255, 270, 297, 272)
        self.assertTrue(_same_local_pigment(previous, color, selected, bounds, 0))
        self.assertFalse(_same_local_pigment(previous, -color, selected, bounds, 0))
        self.assertFalse(_same_local_pigment(previous, np.zeros_like(color), selected, bounds, 0))
        shifted = np.roll(selected, 120, axis=1)
        self.assertFalse(_same_local_pigment(previous, np.roll(color, 120, axis=1), shifted, (375, 270, 417, 272), 0))

    def test_fragment_recovery_measures_a_new_ridge_after_the_light_changes(self):
        model = Analyzer(self.folder, 100).bed
        reference = next(r for r in model.references if r.name == "parked.png")
        previous = self.parked.copy()
        ImageDraw.Draw(previous).rectangle((258, 271, 337, 307), fill=(51, 86, 172))
        decision, view = model.inspect(previous, {**self.idle, "filename": "blue.gcode"})
        self.assertEqual(decision["status"], "candidate", decision)
        self.assertEqual(view.evidence["signal"], "pigment")
        match = ChamberMatch(reference, 1, 25, np.zeros(2), 8, 24)
        bare = Image.fromarray((np.asarray(self.parked, dtype=np.int16) + 25).clip(0, 255).astype(np.uint8))
        strand = bare.copy()
        ImageDraw.Draw(strand).line((269, 293, 327, 285), fill=(94, 139, 221), width=3)
        self.assertIsNone(_fine_trace(strand, [match], None, reference.mask))
        visible = _fine_trace(strand, [match], None, reference.mask, previous_material=view)
        self.assertIsNotNone(visible)
        _, (left, top, right, bottom) = visible
        self.assertTrue(left <= 295 < right and top <= 289 < bottom)
        self.assertIsNone(_fine_trace(bare, [match], None, reference.mask, previous_material=view))

    def test_an_obstruction_fringe_and_an_adjacent_different_surface_stay_separate(self):
        image = Image.new("RGB", (640, 360), (55, 55, 55))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 212, 359), fill=(135, 95, 78))
        draw.rectangle((213, 230, 245, 270), fill=(86, 130, 176))
        frame = _frame(image)
        outside = np.zeros(frame.tone.shape, bool)
        outside[:, :102] = True
        visible = ~outside
        separated = _separate_obstruction(frame, visible, outside, visible)
        self.assertFalse(separated[117, 104])
        self.assertTrue(separated[125, 110])
