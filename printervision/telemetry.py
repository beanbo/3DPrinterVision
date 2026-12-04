"""Identity and freshness checks shared by the read-only detectors."""
from __future__ import annotations

import math


def fresh(printer: dict | None) -> bool:
    if not printer or printer.get("connected") is not True:
        return False
    age = printer.get("last_message_age")
    return type(age) in (float, int) and 0 <= age <= 15


def active_print(printer: dict | None) -> bool:
    if not fresh(printer) or printer.get("status") != 2:
        return False
    state = printer.get("native_state") or printer.get("state")
    layer = printer.get("current_layer")
    return state == "printing" and type(layer) is int and layer >= 1 and bool(printer.get("filename"))


def coordinates(printer: dict) -> tuple[float, float, float] | None:
    head = printer.get("head")
    if not isinstance(head, dict):
        return None
    values = tuple(head.get(axis) for axis in "xyz")
    if all(type(value) in (float, int) and math.isfinite(value) for value in values):
        return values
    return None


def idle(printer: dict) -> bool:
    return printer.get("status_name") == "Idle" and not any(
        printer.get(key) in ("printing", "paused") for key in ("state", "native_state"))


def same_print(current: dict, previous: dict) -> bool:
    if not current.get("filename") or current["filename"] != previous.get("filename"):
        return False
    for key in ("uuid", "job_id"):
        if current.get(key) and previous.get(key) and current[key] != previous[key]:
            return False
    layer, old_layer = current.get("current_layer"), previous.get("current_layer")
    return not (type(layer) is int and type(old_layer) is int and layer < old_layer)


def comparable_idle_pose(current: dict | None, previous: dict | None) -> bool:
    if not fresh(current) or not fresh(previous) or not idle(current) or not idle(previous):
        return False
    if current.get("light") != 1 or previous.get("light") != 1 or not same_print(current, previous):
        return False
    pose, old_pose = coordinates(current), coordinates(previous)
    return pose is not None and old_pose is not None and math.dist(pose, old_pose) <= 0.5
