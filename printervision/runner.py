"""Capture, replay and follow datasets without issuing printer commands."""
from __future__ import annotations

from datetime import datetime
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path
import time

from PIL import Image

from .camera import capture, printer_status, summarize_printer
from .pipeline import Analyzer, ObservationLog, frame_path, load_frame, parse_time, timestamp


TERMINAL_STATES = {"completed", "failed", "stopped", "calibration_check"}


def _source_status(source: Path) -> dict:
    try:
        data = json.loads((source / "status.json").read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _rows(stream, *, follow: bool):
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            return
        if follow and not line.endswith(b"\n"):
            stream.seek(offset)
            return
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("minute")) is not int or row["minute"] < 0:
                raise ValueError("Invalid sample number")
        except (UnicodeError, ValueError) as error:
            raise ValueError(f"Invalid source record at byte {offset}") from error
        yield row


def _process_row(source: Path, row: dict, analyzer: Analyzer) -> dict:
    try:
        name = row.get("frame")
        if name is None:
            return analyzer.observe(row, None)
        if not isinstance(name, str):
            raise ValueError("Frame path must be a string")
        image = load_frame(frame_path(source, name))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return analyzer.observe({**row, "frame": None}, None, f"Frame unavailable: {error}")
    return analyzer.observe(row, image)


def replay(source: Path, output: Path, analyzer: Analyzer, *, follow: bool, poll_seconds: float = 5) -> None:
    source, output = source.resolve(), output.resolve()
    if source == output or output.is_relative_to(source):
        raise ValueError("Choose a separate analysis output directory")
    stream = (source / "results.jsonl").open("rb")
    with stream:
        log = ObservationLog(output, "watch" if follow else "replay", str(source))
        try:
            while True:
                for row in _rows(stream, follow=follow):
                    log.append(_process_row(source, row, analyzer))
                if not follow:
                    log.finish("completed", "End of recording")
                    return
                source_state = _source_status(source)
                planned_end = parse_time(source_state.get("planned_end"))
                source_end = planned_end and time.time() > planned_end.timestamp() + poll_seconds
                if source_state.get("state") in TERMINAL_STATES or source_end:
                    # The terminal status may land between the first read and this check.
                    for row in _rows(stream, follow=False):
                        log.append(_process_row(source, row, analyzer))
                    log.finish("completed", "Source recording ended")
                    return
                time.sleep(poll_seconds)
        except KeyboardInterrupt:
            log.finish("stopped", "Stopped by the operator")
        except Exception as error:
            log.finish("failed", f"{type(error).__name__}: {error}")
            raise


def _sample(host: str, output: Path, number: int) -> tuple[dict, Image.Image | None, str | None]:
    printer = summarize_printer(printer_status(host))
    row = {"time": timestamp(), "minute": number, "frame": None, "printer": printer}
    try:
        jpeg, received, elapsed = capture(host)
        row.update(camera_bytes=received, capture_ms=elapsed)
        image = load_frame(BytesIO(jpeg))
    except (OSError, ValueError, HTTPException, Image.DecompressionBombError) as error:
        return row, None, f"Camera frame unavailable: {error}"
    relative = Path("frames") / f"{number:05d}.jpg"
    destination = output / relative
    temporary = destination.with_suffix(".tmp")
    # A replay must decode the same JPEG that the live detector saw.
    temporary.write_bytes(jpeg)
    temporary.replace(destination)
    row["frame"] = relative.as_posix()
    return row, image, None


def collect(host: str, output: Path, analyzer: Analyzer, *, duration_hours: float, interval: int) -> None:
    log = ObservationLog(output, "collect", "CC2 camera")
    started = time.time()
    end = started + duration_hours * 3600
    log.state["planned_end"] = datetime.fromtimestamp(end).astimezone().isoformat(timespec="seconds")
    log.state["interval_seconds"] = interval
    log.save_status()
    failures = 0
    backoff_until = 0
    next_sample = 0
    try:
        (output / "frames").mkdir()
        while (now := time.time()) < end:
            slot = int((now - started) / interval)
            if slot < next_sample:
                time.sleep(min(5, max(0.05, min(started + next_sample * interval, end) - now)))
                continue
            if slot < backoff_until:
                row = {"time": timestamp(), "minute": slot, "frame": None, "printer": None}
                image, error = None, "Camera backoff after capture errors"
            else:
                row, image, error = _sample(host, output, slot)
                failures = failures + 1 if error else 0
                backoff_until = slot + min(10, 2 ** min(failures - 1, 4)) if failures else 0
            log.append(analyzer.observe(row, image, error))
            next_sample = slot + 1
        log.finish("completed", "Capture window ended")
    except KeyboardInterrupt:
        log.finish("stopped", "Stopped by the operator")
    except Exception as error:
        log.finish("failed", f"{type(error).__name__}: {error}")
        raise
