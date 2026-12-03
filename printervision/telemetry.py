"""Identity and freshness checks shared by the read-only detectors."""
from __future__ import annotations

import math


def fresh(printer: dict | None) -> bool:
    if not printer or printer.get("connected") is not True:
        return False
    age = printer.get("last_message_age")
    return type(age) in (float, int) and 0 <= age <= 15


def coordinates(printer: dict) -> tuple[float, float, float] | None:
    head = printer.get("head")
    if not isinstance(head, dict):
        return None
    values = tuple(head.get(axis) for axis in "xyz")
    if all(type(value) in (float, int) and math.isfinite(value) for value in values):
        return values
    return None


def same_print(current: dict, previous: dict) -> bool:
    if not current.get("filename") or current["filename"] != previous.get("filename"):
        return False
    for key in ("uuid", "job_id"):
        if current.get(key) and previous.get(key) and current[key] != previous[key]:
            return False
    layer, old_layer = current.get("current_layer"), previous.get("current_layer")
    return not (type(layer) is int and type(old_layer) is int and layer < old_layer)
