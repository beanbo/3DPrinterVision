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


def _plate_features(image: Image.Image, polygon: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray] | None:
    if abs(image.width / image.height - 16 / 9) > 0.06:
        return None
    grayscale = image.convert("L").resize(_SIZE, Image.Resampling.BILINEAR)
    tone = np.asarray(grayscale.filter(ImageFilter.GaussianBlur(0.55)), dtype=np.float32)
    mask = Image.new("1", _SIZE)
    ImageDraw.Draw(mask).polygon(polygon, fill=1)
    roi = np.asarray(mask)
    if np.count_nonzero(roi) < _PATCH * _PATCH:
        return None
    dark, light = np.quantile(tone[roi], (0.05, 0.95))
    if light < 30 or light - dark < 8:
        return None
    return tone, roi


def _features(image: Image.Image, z: float) -> tuple[np.ndarray, np.ndarray] | None:
    # The plate moves down in the image as the layer height increases.
    y_shift = round(np.clip(z - 9, -7, 35))
    polygon = [(round(x * 0.75), round((y + y_shift) * 0.75)) for x, y in _PLATE]
    return _plate_features(image, polygon)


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


def _background_distance(image: Image.Image, tone: np.ndarray, roi: np.ndarray, regions: list) -> np.ndarray | None:
    background = roi.copy()
    sx, sy = _SIZE[0] / image.width, _SIZE[1] / image.height
    for x0, y0, x1, y1 in regions:
        background[max(0, round(y0 * sy)):max(0, round(y1 * sy)),
                   max(0, round(x0 * sx)):max(0, round(x1 * sx))] = False
    rows = np.flatnonzero(background.sum(axis=1) >= 25)
    if len(rows) < 4:
        return None
    rgb = np.asarray(image.convert("RGB").resize(_SIZE, Image.Resampling.BILINEAR)
                     .filter(ImageFilter.GaussianBlur(0.55)), dtype=np.float32)
    r, g, b = np.moveaxis(rgb, -1, 0)
    channels = np.dstack((0.6 * tone, r - g, b - g))
    # The far end of the plate is darker. Estimate its appearance at each row
    # from the visible surface outside the foreground boxes.
    levels = np.array([np.median(channels[y, background[y]], axis=0) for y in rows])
    expected = np.column_stack([np.interp(np.arange(_SIZE[1]), rows, v) for v in levels.T])
    return np.max(abs(channels - expected[:, None, :]), axis=2)


def _crossing_fraction(lines: np.ndarray) -> float:
    repeated = 0
    for line in lines:
        observed = line[line != 0]
        # Four transitions require repeated returns from filament to plate.
        if np.count_nonzero(observed[1:] != observed[:-1]) >= 4:
            repeated += 1
    return repeated / len(lines)


def _strand_gaps(distance: np.ndarray, roi: np.ndarray, x: int, y: int) -> dict | None:
    margin = _STRIDE // 2
    area = np.s_[max(0, y - margin):y + _PATCH + margin, max(0, x - margin):x + _PATCH + margin]
    visible, patch = roi[area], distance[area]
    contrast = float(np.quantile(patch[visible], 0.88))
    if contrast < 24:
        return None
    bands = np.zeros(patch.shape, dtype=np.int8)
    bands[visible & (patch >= max(17, 0.55 * contrast))] = 1
    bands[visible & (patch <= max(8, 0.26 * contrast))] = -1
    horizontal, vertical = _crossing_fraction(bands), _crossing_fraction(bands.T)
    if min(horizontal, vertical) < 0.125:
        return None
    return {"horizontal_gap_fraction": round(horizontal, 3), "vertical_gap_fraction": round(vertical, 3)}


def _supported_photo_region(windows: dict, stride: int) -> tuple[float, dict]:
    # A single well-placed window can straddle two ordinary parts and their skirts.
    # Require the spatial evidence to survive a shift of the window on the same photo.
    for x, y in sorted(windows, key=lambda point: windows[point][0], reverse=True):
        adjacent = [(i, j) for i, j in ((x - stride, y), (x + stride, y), (x, y - stride), (x, y + stride))
                    if (i, j) in windows]
        if adjacent:
            supporting = [(x, y), *adjacent]
            xs, ys = zip(*supporting)
            score, detail = windows[x, y]
            return score, {**detail, "supporting_windows": len(supporting),
                           "support_region": [min(xs), min(ys), max(xs) + _PATCH, max(ys) + _PATCH]}
    return 0.0, {}


def _score(tone: np.ndarray, roi: np.ndarray, *, still_background: np.ndarray | None = None) -> tuple[float, dict]:
    strength, direction = _ridges(tone)
    noise = float(np.quantile(strength[roi], 0.85))
    cutoff = max(8.0, 4.0 + 2.35 * noise)
    lines = (strength >= cutoff) & roi
    best = 0.0
    checked = 0
    windows = {}
    evidence: dict = {"ridge_cutoff": round(cutoff, 2)}
    start_x, start_y, stride = 36, 126, _STRIDE
    if still_background is not None:
        start_x, start_y, stride = 0, 0, _STRIDE // 2
        # A cropped surface can reach the image boundary. Exclude rolled filter samples.
        lines[:4, :] = lines[-4:, :] = False
        lines[:, :4] = lines[:, -4:] = False
    for y in range(start_y, _SIZE[1] - _PATCH + 1, stride):
        for x in range(start_x, _SIZE[0] - _PATCH + 1, stride):
            area = np.s_[y:y + _PATCH, x:x + _PATCH]
            visible = int(roi[area].sum())
            if visible < _PATCH * _PATCH * 0.8:
                continue
            checked += 1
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
            if score <= best or (still_background is not None and score < _CANDIDATE):
                continue
            detail = {"ridge_density": round(density, 4), "direction_diversity": round(diversity, 4),
                      "region": [x, y, x + _PATCH, y + _PATCH], "region_canvas": list(_SIZE)}
            if still_background is None:
                best = score
                evidence.update(detail)
            else:
                gaps = _strand_gaps(still_background, roi, x, y)
                if gaps is not None:
                    windows[x, y] = (score, {**detail, **gaps})
    if still_background is not None:
        best, detail = _supported_photo_region(windows, stride)
        evidence.update(detail, inspected_windows=checked)
    return round(best, 4), evidence


def review_spaghetti_photo(image: Image.Image, occupancy: dict) -> dict:
    """Localize a visual candidate in a completion photo without assuming a print state."""
    geometry = occupancy.get("evidence", {})
    polygon, regions = geometry.get("polygon"), geometry.get("regions")
    evidence = {"basis": "single completion photo", "image_size": list(image.size)}
    inconclusive = {"status": "unavailable", "score": None, "evidence": evidence}
    if occupancy.get("status") != "candidate" or not polygon or not regions:
        return {**inconclusive, "reason": "A registered plate and visible foreground are required for photo review"}
    sx, sy = _SIZE[0] / image.width, _SIZE[1] / image.height
    features = _plate_features(image, [(round(x * sx), round(y * sy)) for x, y in polygon])
    if features is None:
        return {**inconclusive, "reason": "Insufficient visible plate contrast in the completion photo"}
    tone, roi = features
    distance = _background_distance(image, tone, roi, regions)
    if distance is None:
        return {**inconclusive, "reason": "Too little exposed bed to distinguish loose strands from a surface pattern"}
    score, detail = _score(tone, roi, still_background=distance)
    evidence.update(detail, reference=geometry.get("reference"))
    if not evidence["inspected_windows"]:
        return {**inconclusive, "reason": "No sufficiently large registered area in the completion photo"}
    if score >= _CANDIDATE:
        x0, y0, x1, y1 = evidence["support_region"]
        evidence["region_px"] = [round(x0 / sx), round(y0 / sy), round(x1 / sx), round(y1 / sy)]
        return {"status": "candidate", "score": score, "evidence": evidence,
                "reason": "Irregular strands alternate with exposed bed in the completion photo"}
    return {"status": "clear", "score": score, "evidence": evidence,
            "reason": "No loose-strand pattern in the inspected portion of the completion photo"}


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
