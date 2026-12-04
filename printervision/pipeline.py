"""Run independent detectors and record one reviewable observation per frame."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import time

from PIL import Image

from .deposit import retained_deposits
from .detachment import INSUFFICIENT_FOREGROUND, INSUFFICIENT_OVERLAP, active_print, detect_detachment, pose_distance
from .geometry import BedView
from .occupancy import BedModel, confirm_thin_trace
from .print_material import continuing_matte_face
from .spaghetti import detect_spaghetti, review_spaghetti_photo
from .telemetry import comparable_idle_pose, coordinates, same_print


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
    bed_view: BedView | None = None


class Analyzer:
    def __init__(self, calibration: Path | None, max_gap: float, detachment_lookback: float | None = None):
        self.bed = BedModel(calibration) if calibration is not None else None
        self.max_gap = max_gap
        self.previous: PreviousFrame | None = None
        self.detachment_lookback = max_gap if detachment_lookback is None else detachment_lookback
        self.print_history: deque[PreviousFrame] = deque(maxlen=4)

    def _detachment_references(self, printer: dict, captured_at: datetime) -> list[PreviousFrame]:
        head = coordinates(printer)
        if head is None:
            return []
        candidates = []
        for frame in reversed(self.print_history):
            elapsed = (captured_at - frame.captured_at).total_seconds()
            if elapsed > self.detachment_lookback:
                break
            old_head = coordinates(frame.printer)
            if old_head is None or not same_print(printer, frame.printer):
                continue
            if self.bed and frame.bed_view is None:
                continue
            distance = pose_distance(head, old_head, registered=self.bed is not None)
            if distance is not None:
                candidates.append((distance, frame))
        return [frame for _, frame in sorted(candidates, key=lambda pair: pair[0])]

    @staticmethod
    def _checked(result: dict) -> dict:
        if result.get("status") not in STATUSES:
            raise ValueError("Invalid detection status")
        json.dumps(result, allow_nan=False)
        return result

    @classmethod
    def _run(cls, detector, *args) -> dict:
        try:
            return cls._checked(detector(*args))
        except Exception as error:
            return {**unavailable("Detector error"), "error": f"{type(error).__name__}: {error}"}

    def _occupancy(self, image, printer, previous: PreviousFrame | None, *, photo: bool = False) -> tuple[dict, BedView | None]:
        if self.bed is None:
            return unavailable("No empty-bed calibration"), None
        try:
            earlier = previous.bed_view if previous else None
            stationary = earlier if earlier and comparable_idle_pose(printer, previous.printer) else None
            result, view = self.bed.inspect(image, printer, earlier.evidence if earlier else None,
                                            photo=photo, previous_stationary=stationary)
            if stationary and result.get("evidence", {}).get("confirmed_by_previous_pigment"):
                result["evidence"]["compared_minute"] = previous.minute
            if (previous and view and result["status"] == "unavailable" and self.print_history
                    and active_print(printer) and printer.get("light") == 1):
                head = coordinates(printer)
                for sample in reversed(self.print_history):
                    if previous.minute + 1 - sample.minute > 2:
                        break
                    old_head = coordinates(sample.printer)
                    if (not sample.bed_view or sample.printer.get("light") != 1 or head is None or old_head is None
                            or abs(head[2] - old_head[2]) > 5):
                        continue
                    found = continuing_matte_face(image, sample.image, view, sample.bed_view)
                    if found:
                        result, view = found
                        result["evidence"]["compared_minute"] = sample.minute
                        break
            return self._checked(result), view
        except Exception as error:
            return {**unavailable("Detector error"), "error": f"{type(error).__name__}: {error}"}, None

    def _compare_detachment(self, image, printer, view, earlier):
        pair = (view, earlier.bed_view) if self.bed else None
        result = detect_detachment(image, earlier.image, printer, earlier.printer, pair)
        if result.get("reason") not in (INSUFFICIENT_OVERLAP, INSUFFICIENT_FOREGROUND) or not pair or not all(pair):
            return result
        # A first strand can fall outside the usual conservative polygon. The
        # opposite exposure must independently measure material on the same sheet.
        previous_survey = earlier.bed_view.evidence.get("signal") == "registered deposit"
        if not previous_survey:
            return result
        reference = earlier.bed_view.evidence["reference"]
        if view.evidence.get("signal") != "registered deposit" or view.evidence.get("reference") != reference:
            view = self.bed.deposit_comparison_view(image, reference)
            if view is None:
                return result
            result = detect_detachment(image, earlier.image, printer, earlier.printer, (view, earlier.bed_view))
        if result.get("reason") == INSUFFICIENT_FOREGROUND:
            retained = retained_deposits(earlier.image, image, earlier.bed_view, view)
            if retained is not None:
                result = retained
        result.setdefault("evidence", {})["comparison_reference"] = reference
        return result

    def _detachment(self, image, printer, view, candidates):
        if not candidates:
            return self._run(detect_detachment, image, None, printer, None)
        attempts = []
        first = None
        for earlier in candidates:
            result = self._run(self._compare_detachment, image, printer, view, earlier)
            result.setdefault("evidence", {})["compared_minute"] = earlier.minute
            attempts.append(earlier.minute)
            if first is None:
                first = result
            if result["status"] != "unavailable" or result["reason"] == "Detector error":
                break
            if not self.bed or view is None:
                break
        else:
            result = first
        if len(attempts) > 1:
            result["evidence"]["attempted_minutes"] = attempts
        return result

    def observe(self, row: dict, image: Image.Image | None, error: str | None = None) -> dict:
        started = time.perf_counter()
        completion_photo = row.get("kind") == "completion_photo"
        prior = None if completion_photo else self.previous
        captured_at = parse_time(row.get("time"))
        minute = row["minute"]
        printer = row.get("printer")
        contiguous = (prior is not None and captured_at is not None and prior.minute + 1 == minute
                      and 0 < (captured_at - prior.captured_at).total_seconds() <= self.max_gap)
        prev_image = prior.image if contiguous else None
        prev_printer = prior.printer if contiguous else None
        printing = not completion_photo and active_print(printer)
        if not contiguous or not printing or not active_print(prev_printer) or not same_print(printer, prev_printer):
            self.print_history.clear()
        comparisons = self._detachment_references(printer, captured_at) if self.print_history else []
        # Preserve the specific abstention reason when the immediate pose is unsuitable.
        if not comparisons and contiguous and (captured_at - prior.captured_at).total_seconds() <= self.detachment_lookback:
            comparisons = [prior]
        view = None
        if image is None:
            results = {name: unavailable(error or "No frame was captured") for name in DETECTORS}
        elif completion_photo:
            occupancy, view = self._occupancy(image, None, None, photo=True)
            results = {"occupancy": occupancy, "spaghetti": self._run(review_spaghetti_photo, image, occupancy, view),
                       "detachment": unavailable("A completion photo has no comparable earlier pose")}
        else:
            occupancy, view = self._occupancy(image, printer, prior if contiguous else None)
            if (self.print_history and view and prior.bed_view
                    and printer.get("light") == prev_printer.get("light")):
                head, previous_head = coordinates(printer), coordinates(prev_printer)
                if head and previous_head and abs(head[2] - previous_head[2]) <= 1:
                    occupancy = self._run(confirm_thin_trace, occupancy, view, prior.bed_view)
            results = {
                "occupancy": occupancy,
                "detachment": self._detachment(image, printer, view, comparisons),
                "spaghetti": self._run(detect_spaghetti, image, prev_image, printer, prev_printer,
                                       (view, prior.bed_view if contiguous else None) if self.bed else None),
            }
        self.previous = None
        if image is not None and captured_at and not completion_photo:
            self.previous = PreviousFrame(image, printer, captured_at, minute, view)
        if printing and self.previous:
            self.print_history.append(self.previous)
        else:
            self.print_history.clear()
        observation = {"time": row.get("time"), "minute": minute, "frame": row.get("frame"), "printer": printer,
                       "camera_bytes": row.get("camera_bytes"), "capture_ms": row.get("capture_ms"),
                       "analysis_ms": round((time.perf_counter() - started) * 1000, 3), "detectors": results}
        if completion_photo:
            observation["kind"] = "completion_photo"
        return observation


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
