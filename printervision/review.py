"""Compare independent human labels with logged detector decisions."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from .pipeline import DETECTORS


def _records(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def evaluate(run: Path, labels: Path) -> dict:
    predictions = {row["minute"]: row["detectors"] for row in _records(run / "results.jsonl")}
    reviewed = {}
    for row in _records(labels):
        detector, minute, truth = row["detector"], row["minute"], row["truth"]
        if detector not in DETECTORS or type(minute) is not int or truth not in {"present", "absent", "unknown"}:
            raise ValueError(f"Invalid human label: {row}")
        reviewed[minute, detector] = truth
    results = {name: Counter() for name in DETECTORS}
    for (minute, detector), truth in reviewed.items():
        counts = results[detector]
        status = predictions.get(minute, {}).get(detector, {}).get("status")
        if truth == "unknown":
            counts["unlabeled"] += 1
        elif status is None:
            counts["missing"] += 1
        elif status == "unavailable":
            counts["abstained"] += 1
        elif status == "candidate":
            counts["true_positive" if truth == "present" else "false_positive"] += 1
        else:
            counts["false_negative" if truth == "present" else "true_negative"] += 1
    return {name: dict(counts) for name, counts in results.items()}
