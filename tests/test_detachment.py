from copy import deepcopy
import json
import unittest

import numpy as np
from PIL import Image, ImageDraw

from printervision.detachment import detect_detachment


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
