from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from printervision import pipeline, runner
from printervision.review import evaluate


class PipelineTests(unittest.TestCase):
    def test_completion_photo_cannot_confirm_the_next_live_frame(self):
        analyzer = pipeline.Analyzer(None, max_gap=100)
        shot = Image.new("RGB", (320, 180))
        with patch.object(pipeline, "detect_spaghetti", return_value=pipeline.unavailable("Test")) as live:
            for minute in range(3):
                row = {"minute": minute, "time": f"2026-12-04T10:0{minute}:00+03:00"}
                if minute == 1:
                    row["kind"] = "completion_photo"
                result = analyzer.observe(row, shot)
                if minute == 1:
                    self.assertEqual(result["kind"], "completion_photo")
                    self.assertEqual(result["detectors"]["spaghetti"]["evidence"]["basis"], "single completion photo")
        self.assertEqual([call.args[1] for call in live.call_args_list], [None, None])

    def test_collection_archives_the_exact_jpeg_used_for_inference(self):
        blob = BytesIO()
        Image.effect_noise((720, 405), 28).convert("RGB").save(blob, "JPEG", quality=73)
        original = blob.getvalue()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "frames").mkdir()
            with patch.object(runner, "printer_status", return_value=None), \
                    patch.object(runner, "capture", return_value=(original, len(original), 1)):
                row, live, error = runner._sample("unused", root, 0)
            self.assertIsNone(error)
            path = root / row["frame"]
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(pipeline.load_frame(path).tobytes(), live.tobytes())

    def test_detachment_uses_a_recent_matching_pose_inside_the_same_continuous_job(self):
        analyzer = pipeline.Analyzer(None, max_gap=100, detachment_lookback=180)
        shot = Image.new("RGB", (320, 180))
        def observe(minute, x, job, image=shot):
            printer = {"connected": True, "last_message_age": 0, "status": 2, "state": "printing",
                       "filename": "same.gcode", "uuid": job, "current_layer": minute + 1,
                       "head": {"x": x, "y": 45, "z": 8}}
            row = {"minute": minute, "time": f"2026-11-25T10:{minute:02}:00+03:00", "printer": printer}
            return analyzer.observe(row, image)["detectors"]["detachment"]
        observe(0, 0, "a")
        observe(1, 180, "a")
        self.assertEqual(observe(2, 1, "a")["evidence"]["compared_minute"], 0)
        self.assertEqual(observe(3, 0, "b")["status"], "unavailable")
        observe(4, 180, "b")
        observe(5, 0, "b", None)
        self.assertNotIn("compared_minute", observe(6, 0, "b").get("evidence", {}))
        self.assertNotIn("compared_minute", observe(9, 0, "b").get("evidence", {}))

    def test_temporal_analysis_uses_only_contiguous_frames(self):
        analyzer = pipeline.Analyzer(None, max_gap=100)
        shot = Image.new("RGB", (32, 18))
        with patch.object(pipeline, "detect_detachment", return_value=pipeline.unavailable("Test")) as detect:
            for minute, capture_time in ((0, "10:00:00"), (1, "10:01:00"), (2, "10:04:00"), (4, "10:05:00")):
                analyzer.observe({"time": f"2026-11-25T{capture_time}+03:00", "minute": minute}, shot)
            self.assertEqual([call.args[1] for call in detect.call_args_list], [None, shot, None, None])

    def test_follower_leaves_partial_row_for_next_read(self):
        blob = b'{"minute":0}\n{"minute":1}'
        stream = BytesIO(blob)
        self.assertEqual(list(runner._rows(stream, follow=True)), [{"minute": 0}])
        self.assertEqual(stream.tell(), len(b'{"minute":0}\n'))
        self.assertEqual(list(runner._rows(stream, follow=False)), [{"minute": 1}])

    def test_replay_rejects_external_frame_and_evaluates_abstention(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source", root / "results"
            (source / "frames").mkdir(parents=True)
            Image.new("RGB", (320, 180)).save(source / "outside.jpg")
            (source / "results.jsonl").write_text(json.dumps({"minute": 0, "frame": "outside.jpg"}) + "\n")
            (source / "status.json").write_text('{"state":"completed"}')
            runner.replay(source, output, pipeline.Analyzer(None, 100), follow=True)
            status = json.loads((output / "status.json").read_text())
            self.assertEqual((status["state"], status["samples"], status["frames"]), ("completed", 1, 0))
            labels = root / "labels.jsonl"
            labels.write_text('{"minute":0,"detector":"occupancy","truth":"present"}\n')
            self.assertEqual(evaluate(output, labels)["occupancy"], {"abstained": 1})


if __name__ == "__main__":
    unittest.main()
