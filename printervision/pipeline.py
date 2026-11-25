"""Run independent detectors and record one reviewable observation per frame."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import time

from PIL import Image

from .detachment import detect_detachment
from .occupancy import BedModel
from .spaghetti import detect_spaghetti


DETECTORS = ("occupancy", "detachment", "spaghetti")
STATUSES = ("candidate", "clear", "unavailable")
MAX_FRAME_PIXELS = 4_000_000


def unavailable(reason: str) -> dict:
    return {"status": "unavailable", "score": None, "reason": reason}


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_time(value: str | None) -> datetime | None:
    if value:
        try:
            parsed = datetime.fromisoformat(value)
            return parsed if parsed.tzinfo is not None else None
        except (TypeError, ValueError):
            pass
    return None


def load_frame(source) -> Image.Image:
    with Image.open(source) as image:
        if image.width * image.height > MAX_FRAME_PIXELS:
            raise ValueError("Camera image exceeds the pixel limit")
        frame = image.convert("RGB")
        frame.thumbnail((640, 360), Image.Resampling.LANCZOS)
        return frame


def frame_path(root: Path, name: str) -> Path:
    resolved = (root / name).resolve()
    if not resolved.is_relative_to(root / "frames"):
        raise ValueError("Frame path must be inside the source frames directory")
    return resolved


@dataclass
class PreviousFrame:
    image: Image.Image
    printer: dict | None
    captured_at: datetime
    minute: int


class Analyzer:
    def __init__(self, calibration: Path | None, max_gap: float):
        self.bed = BedModel(calibration) if calibration is not None else None
        self.max_gap = max_gap
        self.previous: PreviousFrame | None = None

    @staticmethod
    def _run(detector, *args) -> dict:
        try:
            result = detector(*args)
            if result.get("status") not in STATUSES:
                raise ValueError("Invalid detection status")
            json.dumps(result, allow_nan=False)
            return result
        except Exception as error:
            return {**unavailable("Detector error"), "error": f"{type(error).__name__}: {error}"}

    def observe(self, row: dict, image: Image.Image | None, error: str | None = None) -> dict:
        started = time.perf_counter()
        prior = self.previous
        captured_at = parse_time(row.get("time"))
        minute = row["minute"]
        printer = row.get("printer")
        contiguous = (prior is not None and captured_at is not None and prior.minute + 1 == minute
                      and 0 < (captured_at - prior.captured_at).total_seconds() <= self.max_gap)
        prev_image = prior.image if contiguous else None
        prev_printer = prior.printer if contiguous else None
        if image is None:
            results = {name: unavailable(error or "No frame was captured") for name in DETECTORS}
        else:
            results = {
                "occupancy": self._run(self.bed.predict, image) if self.bed else unavailable("No empty-bed calibration"),
                "detachment": self._run(detect_detachment, image, prev_image, printer, prev_printer),
                "spaghetti": self._run(detect_spaghetti, image, prev_image, printer, prev_printer),
            }
        self.previous = PreviousFrame(image, printer, captured_at, minute) if image is not None and captured_at else None
        return {"time": row.get("time"), "minute": minute, "frame": row.get("frame"), "printer": printer,
                "camera_bytes": row.get("camera_bytes"), "capture_ms": row.get("capture_ms"),
                "analysis_ms": round((time.perf_counter() - started) * 1000, 3), "detectors": results}


class ObservationLog:
    def __init__(self, path: Path, mode: str, source: str):
        self.path = path
        path.mkdir(parents=True)
        self.state = {"state": "running", "mode": mode, "source": source, "pid": os.getpid(),
                      "started": timestamp(), "samples": 0, "frames": 0}
        self.counts = {name: Counter() for name in DETECTORS}
        self.save_status()

    def save_status(self):
        self.state.update(updated=timestamp(), counts={name: dict(count) for name, count in self.counts.items()})
        draft = self.path / "status.tmp"
        draft.write_text(json.dumps(self.state, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for attempt in range(4):
            try:
                os.replace(draft, self.path / "status.json")
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.04)

    def append(self, observation: dict):
        with (self.path / "results.jsonl").open("a", encoding="utf-8", newline="\n") as log:
            log.write(json.dumps(observation, ensure_ascii=False, allow_nan=False) + "\n")
        self.state["samples"] += 1
        self.state["frames"] += int(observation["frame"] is not None)
        self.state["last_minute"] = observation["minute"]
        self.state["last_time"] = observation["time"]
        for name, result in observation["detectors"].items():
            self.counts[name][result["status"]] += 1
        self.save_status()

    def finish(self, state: str, reason: str):
        self.state.update(state=state, reason=reason, ended=timestamp())
        self.save_status()
