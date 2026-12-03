"""Experimental filament-tangle scoring for the stock Centauri Carbon 2 camera."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .telemetry import fresh, same_print


_SIZE = (480, 270)
# Mask the rails, side panel, and printed markings on the front edge of the plate.
_PLATE = ((64, 215), (173, 181), (441, 184), (583, 200),
          (545, 230), (452, 275), (311, 325), (122, 327), (70, 306))
_DIRECTIONS = ((0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (2, -1), (2, -2), (1, -2))
_PATCH = 36
_STRIDE = 18
_CANDIDATE = 0.50


def _height(printer: dict | None) -> tuple[float | None, str]:
    if not printer or printer.get("connected") is not True:
        return None, "Printer state unavailable"
    if not fresh(printer):
        return None, "Printer state is stale"
    state = printer.get("native_state") or printer.get("state")
    if printer.get("status") != 2 or state != "printing":
        return None, "Print is not in progress"
    head = printer.get("head")
    z = head.get("z") if isinstance(head, dict) else None
    if type(z) not in (int, float) or not math.isfinite(z) or not -1 <= z <= 65:
        return None, "Bed pose is outside the calibrated view"
    return float(z), ""


def _features(image: Image.Image, z: float) -> tuple[np.ndarray, np.ndarray] | None:
    if abs(image.width / image.height - 16 / 9) > 0.06:
        return None
    grayscale = image.convert("L").resize(_SIZE, Image.Resampling.BILINEAR)
    tone = np.asarray(grayscale.filter(ImageFilter.GaussianBlur(0.55)), dtype=np.float32)
    # The plate moves down in the image as the layer height increases.
    y_shift = round(np.clip(z - 9, -7, 35))
    polygon = [(round(x * 0.75), round((y + y_shift) * 0.75)) for x, y in _PLATE]
    mask = Image.new("1", _SIZE)
    ImageDraw.Draw(mask).polygon(polygon, fill=1)
    roi = np.asarray(mask)
    dark, light = np.quantile(tone[roi], (0.05, 0.95))
    if light < 30 or light - dark < 8:
        return None
    return tone, roi


def _ridges(tone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    strength = np.zeros_like(tone)
    direction = np.zeros(tone.shape, dtype=np.uint8)
    for index, (dy, dx) in enumerate(_DIRECTIONS):
        # A strand contrasts with both sides. An isolated edge contrasts with only one.
        above = tone - np.roll(tone, (-dx, dy), axis=(0, 1))
        below = tone - np.roll(tone, (dx, -dy), axis=(0, 1))
        ridge = np.where(above * below > 0, np.minimum(abs(above), abs(below)), 0)
        along = np.minimum(np.roll(ridge, (dy, dx), axis=(0, 1)), np.roll(ridge, (-dy, -dx), axis=(0, 1)))
        ridge = np.minimum(ridge, along)
        stronger = ridge > strength
        strength[stronger] = ridge[stronger]
        direction[stronger] = index
    return strength, direction


def _score(tone: np.ndarray, roi: np.ndarray) -> tuple[float, dict]:
    strength, direction = _ridges(tone)
    noise = float(np.quantile(strength[roi], 0.85))
    cutoff = max(8.0, 4.0 + 2.35 * noise)
    lines = (strength >= cutoff) & roi
    best = 0.0
    evidence: dict = {"ridge_cutoff": round(cutoff, 2)}
    for y in range(126, _SIZE[1] - _PATCH + 1, _STRIDE):
        for x in range(36, _SIZE[0] - _PATCH + 1, _STRIDE):
            area = np.s_[y:y + _PATCH, x:x + _PATCH]
            visible = int(roi[area].sum())
            if visible < _PATCH * _PATCH * 0.8:
                continue
            selected = lines[area]
            count = int(selected.sum())
            density = count / visible
            if density < 0.025:
                continue
            histogram = np.bincount(direction[area][selected], minlength=len(_DIRECTIONS))
            dominant = np.partition(histogram, -2)[-2:].sum()
            diversity = 1 - float(dominant) / count
            # Parallel walls and rectilinear infill have most energy in one or two directions.
            density_score = min(1.0, (density - 0.025) / 0.095)
            diversity_score = max(0.0, min(1.0, (diversity - 0.22) / 0.40))
            score = density_score * diversity_score
            if score > best:
                best = score
                evidence.update(ridge_density=round(density, 4), direction_diversity=round(diversity, 4),
                                region=[x, y, x + _PATCH, y + _PATCH], region_canvas=list(_SIZE))
    return round(best, 4), evidence


def detect_spaghetti(
    image: Image.Image,
    previous: Image.Image | None,
    printer: dict | None,
    previous_printer: dict | None,
) -> dict:
    """Flag dense, locally tangled strand patterns. The score is a heuristic, not a probability."""
    z, reason = _height(printer)
    if z is None:
        return {"status": "unavailable", "score": None, "reason": reason}
    features = _features(image, z)
    if features is None:
        return {"status": "unavailable", "score": None, "reason": "Camera view is dark, obscured or uncalibrated"}
    score, evidence = _score(*features)
    if score < _CANDIDATE:
        return {"status": "clear", "score": score, "evidence": evidence, "reason": "No strong tangled-strand pattern"}
    old_z, _ = _height(previous_printer)
    if (previous is not None and previous.size == image.size and old_z is not None and abs(z - old_z) <= 6
            and same_print(printer, previous_printer)):
        old_features = _features(previous, old_z)
        if old_features is not None:
            old_score, old_evidence = _score(*old_features)
            evidence["previous_score"] = old_score
            if old_score >= _CANDIDATE:
                region, old_region = evidence["region"], old_evidence["region"]
                if max(abs(region[i] - old_region[i]) for i in (0, 1)) <= _STRIDE:
                    return {"status": "candidate", "score": score, "evidence": evidence,
                            "reason": "A tangled-strand pattern persists in the same area"}
    return {"status": "unavailable", "score": None, "evidence": {**evidence, "frame_score": score},
            "reason": "A tangled-strand pattern needs a second comparable view"}
