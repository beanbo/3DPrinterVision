from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from printervision.detachment import detect_detachment
from printervision.geometry import BedView


def printer(layer=12):
    return {"connected": True, "last_message_age": 2, "status": 2, "state": "printing", "filename": "test.gcode",
            "current_layer": layer, "head": {"x": 140.0, "y": 125.0, "z": 8.0}}


def view(parts=(), exposure=0, moved_head=False):
    rng = np.random.default_rng(108)
    height, width = 360, 640
    texture = rng.integers(-8, 9, (height, width))
    tone = np.clip(61 + texture + exposure, 0, 255).astype(np.uint8)
    image = Image.fromarray(tone).convert("RGB")
    draw = ImageDraw.Draw(image)
    x = 310 if moved_head else 100
    draw.rectangle((x, 51, x + 230, 176), fill=(145 + exposure,) * 3)
    for bounds, value in parts:
        draw.rounded_rectangle(bounds, radius=6, fill=(value + exposure,) * 3)
    return image


def registered_scene(*, shift=0, angle=0, compact=False, moved_head=False, covered=False, neutral=None):
    image = view(moved_head=moved_head)
    draw = ImageDraw.Draw(image)
    pigment = np.zeros((180, 320), dtype=bool)
    foreground = pigment.copy()
    exposed = ~foreground
    bounds = (180 + shift, 248, 260 + shift, 278)
    if compact:
        bounds = (201 + shift, 244, 239 + shift, 282)
    if covered:
        draw.rectangle((174, 241, 270, 284), fill=(24, 25, 27))
        exposed[120:143, 87:136] = False
    else:
        mask = Image.new("1", image.size)
        ImageDraw.Draw(mask).rectangle(bounds, fill=1)
        if angle:
            mask = mask.rotate(angle, center=(220 + shift, 263))
        image.paste((210, 108, 61), mask=mask)
        pigment = np.asarray(mask.resize((320, 180), Image.Resampling.NEAREST))
        foreground |= pigment
    if neutral:
        draw.rectangle((360, 232, 405, 254), fill=(170,) * 3 if neutral == "visible" else (25,) * 3)
        exposed[116:128, 180:203] = False
        foreground[116:127, 180:202] = neutral == "visible"
    evidence = {"reference": "registered.jpg", "polygon": [(30, 216), (600, 210), (525, 335), (42, 336)]}
    return image, BedView(image.size, evidence, foreground, pigment, np.zeros((*pigment.shape, 2)), exposed & ~foreground)


class DetachmentTests(unittest.TestCase):
    part = ((145, 237, 235, 282), 145)

    def test_moving_dark_part_under_small_exposure_change(self):
        old = view([((135, 239, 212, 281), 19)])
        actual = view([((273, 241, 350, 283), 19)], exposure=9)
        result = detect_detachment(actual, old, printer(13), printer())
        self.assertEqual(result["status"], "candidate")
        self.assertGreater(result["evidence"]["to_box"][0], result["evidence"]["from_box"][2])
        json.dumps(result, allow_nan=False)

    def test_disappearing_part(self):
        result = detect_detachment(view(), view([self.part]), printer(13), printer())
        self.assertEqual(result["status"], "candidate")
        self.assertIn("from_box", result["evidence"])
        self.assertNotIn("to_box", result["evidence"])

    def test_a_missing_registered_pose_cannot_use_the_nominal_search_area(self):
        result = detect_detachment(view(), view([self.part]), printer(13), printer(), (None, None))
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("registered bed view", result["reason"])

    def test_steady_and_growing_parts_stay_clear(self):
        old = view([self.part])
        for actual in (old, view([((140, 229, 244, 287), 145)]), view([self.part], exposure=12)):
            with self.subTest():
                result = detect_detachment(actual, old, printer(13), printer())
                self.assertEqual(result["status"], "clear")

    def test_toolhead_motion_is_not_detachment(self):
        current = printer(13)
        current["head"]["x"] += 42
        result = detect_detachment(view(), view([self.part]), current, printer())
        self.assertEqual(result["status"], "unavailable")
        result = detect_detachment(view(moved_head=True), view([self.part]), printer(13), printer())
        self.assertEqual(result["status"], "unavailable")

    def test_moderate_head_motion_requires_more_than_a_single_loss(self):
        current = printer(13)
        current["head"]["x"] += 31
        old = view([self.part])
        self.assertEqual(detect_detachment(old, old, current, printer())["status"], "clear")
        self.assertEqual(detect_detachment(view(), old, current, printer())["status"], "unavailable")

    def test_dark_camera_frame_is_unavailable(self):
        dark = Image.new("RGB", (640, 360))
        result = detect_detachment(dark, view([self.part]), printer(13), printer())
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("dark", result["reason"])

    def test_registered_coloured_footprint_can_shift_with_most_pixels_still_overlapping(self):
        old, ov = registered_scene()
        current = printer(13)
        current["head"]["x"] += 66
        image, cv = registered_scene(shift=10, moved_head=True)
        answer = detect_detachment(image, old, current, printer(), (cv, ov))
        self.assertEqual(answer["status"], "candidate", answer)
        self.assertEqual(answer["evidence"]["footprint_shift_px"], [10, 0])
        self.assertLess(answer["evidence"]["to_box"][0], answer["evidence"]["from_box"][2])
        json.dumps(answer, allow_nan=False)

    def test_changed_carriage_can_compare_only_when_all_previous_material_stays_visible(self):
        current = printer(13)
        current["head"]["x"] += 66
        old, ov = registered_scene(neutral="visible")
        for neutral, expected in (("visible", "clear"), ("covered", "unavailable")):
            with self.subTest(neutral=neutral):
                image, cv = registered_scene(moved_head=True, neutral=neutral)
                answer = detect_detachment(image, old, current, printer(), (cv, ov))
                self.assertEqual(answer["status"], expected, answer)

    def test_covered_coloured_footprint_remains_inconclusive(self):
        old, ov = registered_scene()
        image, cv = registered_scene(covered=True)
        answer = detect_detachment(image, old, printer(13), printer(), (cv, ov))
        self.assertEqual(answer["status"], "unavailable", answer)

    def test_registered_elongated_piece_turns_around_its_existing_center(self):
        old, ov = registered_scene()
        image, cv = registered_scene(angle=32)
        answer = detect_detachment(image, old, printer(13), printer(), (cv, ov))
        self.assertEqual(answer["status"], "candidate", answer)
        self.assertAlmostEqual(answer["evidence"]["rotation_degrees"], 32, delta=3)

    def test_corner_orientation_can_show_a_compact_piece_turning_in_place(self):
        old, ov = registered_scene(compact=True)
        image, cv = registered_scene(compact=True, angle=35)
        answer = detect_detachment(image, old, printer(13), printer(), (cv, ov))
        self.assertEqual(answer["status"], "candidate", answer)
        self.assertEqual(answer["evidence"]["contour_symmetry_degrees"], 90)
        self.assertAlmostEqual(answer["evidence"]["rotation_degrees"] % 90, 35, delta=4)

    def test_alignment_from_rim_cannot_displace_an_optically_stationary_piece(self):
        image, current_view = registered_scene()

        def shifted(old, new, bed):
            return np.roll(old, 5, axis=0), (0, 5), 1.0

        with patch("printervision.detachment._align", side_effect=shifted):
            answer = detect_detachment(image, image, printer(13), printer(), (current_view, current_view))
        self.assertEqual(answer["status"], "unavailable", answer)
        self.assertIn("alignment", answer["reason"])

    def test_bad_rim_fit_requires_independent_texture_for_a_local_alert(self):
        old, ov = registered_scene()
        moved, cv = registered_scene(shift=14)
        generator = np.random.default_rng(907)
        grain = generator.integers(30, 94, (360, 640), dtype=np.uint8)

        def surface(image, texture):
            rgb = np.asarray(image).copy()
            exposed = (rgb[:, :, 0] == rgb[:, :, 2]) & (rgb[:, :, 0] < 75)
            rgb[exposed] = texture[exposed, None]
            return Image.fromarray(rgb)

        with patch("printervision.detachment._align", side_effect=lambda a, b, mask: (a, (0, 0), 20.0)):
            before = surface(old, grain)
            visible = detect_detachment(surface(moved, grain), before, printer(13), printer(), (cv, ov))
            self.assertEqual(visible["status"], "candidate", visible)
            self.assertGreaterEqual(visible["evidence"]["texture_anchors"], 6)
            different = surface(moved, generator.permutation(grain, axis=1))
            rejected = detect_detachment(different, before, printer(13), printer(), (cv, ov))
            self.assertEqual(rejected["status"], "unavailable", rejected)
            steady = detect_detachment(before, before, printer(13), printer(), (ov, ov))
            self.assertEqual(steady["status"], "unavailable", steady)

    def test_stale_inactive_or_different_job_is_unavailable(self):
        old, actual = view([self.part]), view()
        changes = ({"last_message_age": 16}, {"state": "paused"}, {"status": 1}, {"filename": "another.gcode"},
                   {"current_layer": 4}, {"head": None}, {"head": {"x": 140.0, "y": 125.0, "z": 23.0}})
        for change in changes:
            with self.subTest(change=change):
                current = deepcopy(printer(13))
                current.update(change)
                self.assertEqual(detect_detachment(actual, old, current, printer())["status"], "unavailable")
        self.assertEqual(detect_detachment(actual, None, printer(13), None)["status"], "unavailable")
