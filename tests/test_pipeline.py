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
