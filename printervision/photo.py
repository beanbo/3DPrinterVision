"""Positive material evidence in fixed-camera stills that have no height telemetry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .geometry import BedView, _clusters

if TYPE_CHECKING:
    from .occupancy import Frame, Reference


@dataclass(frozen=True)
class ChamberMatch:
    reference: Reference
    gain: float
    offset: float
    color_bias: np.ndarray
    anchors: int
    side_error: float


def _match_chamber(frame: Frame, reference: Reference) -> ChamberMatch | None:
    # Rails and chassis panels in the 320 x 180 stock-camera view. A print can
    # hide the centre or one side, so check the blocks independently.
    accepted = []
    rows, columns = set(), set()
    for row, (top, bottom) in enumerate(((6, 28), (29, 52), (54, 78), (82, 104))):
        bands = ((8, 84), (117, 193), (231, 308)) if row < 3 else ((8, 48), None, (274, 308))
        for column, bounds in enumerate(bands):
            if bounds is None:
                continue
            area = np.s_[top:bottom:2, bounds[0]:bounds[1]:2]
            old, new = reference.frame.tone[area].ravel(), frame.tone[area].ravel()
            old_span, new_span = np.ptp(np.percentile([old, new], (10, 90), axis=1), axis=0)
            if old_span < 11 or new_span < 7:
                continue
            gain = new_span / old_span
            old_detail, new_detail = old - old.mean(), new - new.mean()
            correlation = (old_detail @ new_detail) / max(1.0, np.linalg.norm(old_detail) * np.linalg.norm(new_detail))
            if not 0.4 < gain < 2.1 or correlation < 0.83:
                continue
            difference = new - gain * old
            if np.quantile(abs(difference - np.median(difference)), 0.85) > max(9, 0.2 * new_span):
                continue
            accepted.append((area, gain))
            rows.add(row)
            columns.add(column)
    if len(accepted) < 4 or len(rows) < 2 or len(columns) < 2:
        return None
    gain = float(np.median([value for _, value in accepted]))
    levels = np.concatenate([(frame.tone[area] - gain * reference.frame.tone[area]).ravel() for area, _ in accepted])
    colors = np.vstack([(frame.chroma[area] - gain * reference.frame.chroma[area]).reshape(-1, 2)
                        for area, _ in accepted])
    offset = float(np.median(levels))
    residual = abs(frame.tone - gain * reference.frame.tone - offset)
    # Lower side panels and the adjacent margins change as the bed moves.
    # Use distributed tiles so a part occluding one side cannot select the pose.
    tiles = [residual[y:y + 13:2, x:x + 23:2] for y in range(80, 159, 14) for x in (11, 42, 73, 222, 253, 284)]
    errors = np.median(tiles, axis=(1, 2))
    side_error = float(np.median(errors) + 0.4 * np.quantile(errors, 0.7))
    return ChamberMatch(reference, gain, offset, np.median(colors, axis=0), len(accepted), side_error)


def _outside_occlusion(different: np.ndarray, edges: np.ndarray) -> np.ndarray:
    # Follow coherent changes from the top and upper side walls. Strong edges in
    # the current image separate an obstructing arm from a distinct printed part.
    height, width = different.shape
    small = Image.fromarray(different.astype(np.uint8) * 255).resize((width // 2, height // 2), Image.Resampling.BOX)
    surface = (np.array(small.filter(ImageFilter.MaxFilter(5))) > 90) & ~edges
    surface[0] = True
    surface[:43, 0] = surface[:43, -1] = True
    writable = Image.fromarray(surface.astype(np.uint8)).copy()
    ImageDraw.floodfill(writable, (0, 0), 2)
    return np.asarray(Image.fromarray(np.asarray(writable) == 2).resize((width, height), Image.Resampling.NEAREST))


def _chamber_masks(frame: Frame, matches: list[ChamberMatch]):
    upper = np.full_like(frame.tone, -np.inf)
    lower = np.full_like(frame.tone, np.inf)
    color_distance = np.full_like(frame.tone, np.inf)
    saturation = np.full_like(frame.tone, np.inf)
    votes = np.zeros(frame.tone.shape, np.uint8)
    reduced = np.dstack((frame.tone, frame.chroma))[::2, ::2]
    edges = np.zeros(reduced.shape[:2], dtype=bool)
    for axis in (0, 1):
        gradient = abs(np.roll(reduced, -1, axis=axis) - np.roll(reduced, 1, axis=axis))
        edges |= (gradient[:, :, 0] > 29) | (gradient[:, :, 1:].max(axis=2) > 20)
    cutoff = min(m.side_error for m in matches) + 7
    nearby = [m for m in matches if m.side_error <= cutoff]
    for match in matches:
        ref = match.reference.frame
        expected = match.gain * ref.tone + match.offset
        residual = abs(frame.chroma - match.gain * ref.chroma - match.color_bias).max(axis=2)
        votes += _outside_occlusion((abs(frame.tone - expected) > 20) | (residual > 22), edges)
        if match.side_error <= cutoff:
            upper = np.maximum(upper, expected)
            lower = np.minimum(lower, expected)
            color_distance = np.minimum(color_distance, residual)
            saturation = np.minimum(saturation, abs(frame.chroma - match.color_bias).max(axis=2))
    upper = np.asarray(Image.fromarray(upper.clip(0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)))
    lower = np.asarray(Image.fromarray(lower.clip(0, 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5)))
    bright = (frame.tone > upper + 30.0) & (frame.tone > 92)
    dark = (frame.tone < lower - 28.0) & (frame.tone < 70)
    pigment = (color_distance > 25) & (saturation > 31)
    markings = np.logical_or.reduce([m.reference.markings for m in nearby])
    distinct = (bright & ~markings) | pigment
    # The union only delimits where material could be visible at these heights.
    # It cannot establish the outline of the plate in this specific photograph.
    surfaces = np.logical_or.reduce([m.reference.mask for m in nearby])
    possible = np.array(Image.fromarray(surfaces.astype(np.uint8)).filter(ImageFilter.MaxFilter(9)), dtype=bool)
    possible[:, :12] = possible[:, -12:] = False
    return possible, distinct, dark, votes > len(matches) / 2


def _material_region(frame: Frame, visible: np.ndarray, signal: np.ndarray, minimum: int, view: BedView | None,
                     dark_only: bool = False):
    foreground = visible & (view.foreground if view else signal)
    colors = np.dstack((frame.tone, frame.chroma)) if view else None
    component_minimum = 18 if view and minimum == 35 else minimum
    for count, box in _clusters(foreground, minimum=component_minimum):
        left, top, right, bottom = box
        if min(right - left, bottom - top) < 4:
            continue
        if dark_only:
            height, width = visible.shape
            if left < 4 or top < 4 or right + 4 > width or bottom + 4 > height:
                continue
            surroundings = (frame.tone[top - 4:top, left:right], frame.tone[bottom:bottom + 4, left:right],
                            frame.tone[top:bottom, left - 4:left], frame.tone[top:bottom, right:right + 4])
            interior = frame.tone[top:bottom, left:right][foreground[top:bottom, left:right]]
            if min(np.median(side) for side in surroundings) - np.median(interior) < 25:
                continue
        if view:
            # A small area can disappear into a whole-sheet score. Compare its
            # appearance with calibrated, exposed pixels immediately around it.
            area = np.s_[top:bottom, left:right]
            ring = np.s_[max(0, top - 4):bottom + 4, max(0, left - 4):right + 4]
            exposed = view.exposed[ring]
            if np.count_nonzero(exposed) < max(16, 0.12 * count) or (right - left) * (bottom - top) >= 6 * count:
                continue
            contrast = np.median(colors[area][foreground[area]], axis=0) - np.median(colors[ring][exposed], axis=0)
            if count < minimum or abs(contrast).max() < 27:
                # The calibrated foreground can consist of just a few dark side
                # walls when a black part and the sheet have the same top colour.
                inside = left >= 4 and top >= 4 and right + 4 < visible.shape[1] and bottom + 4 < visible.shape[0]
                if not inside or contrast[0] > -18 or exposed.sum() < 24:
                    continue
        return count, box
    return None


def _fine_features(image: Image.Image):
    rgb = image.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(0.6))
    pixels = np.asarray(rgb, dtype=np.int16)
    colors = pixels[:, :, [0, 2]] - pixels[:, :, [1]]
    tone = np.asarray(rgb.convert("L"), dtype=np.int16)
    ridge = np.zeros_like(tone)
    for dy, dx in ((0, 3), (3, 0), (2, 2), (2, -2)):
        far = tone - np.roll(tone, (dy, dx), axis=(0, 1))
        near = tone - np.roll(tone, (-dy, -dx), axis=(0, 1))
        ridge = np.maximum(ridge, np.minimum(far, near))
    return colors, ridge


def _neighborhood_max(values: np.ndarray, radius: int) -> np.ndarray:
    horizontal = values.copy()
    for offset in range(1, radius + 1):
        np.maximum(horizontal[:, offset:], values[:, :-offset], out=horizontal[:, offset:])
        np.maximum(horizontal[:, :-offset], values[:, offset:], out=horizontal[:, :-offset])
    expanded = horizontal.copy()
    for offset in range(1, radius + 1):
        np.maximum(expanded[offset:], horizontal[:-offset], out=expanded[offset:])
        np.maximum(expanded[:-offset], horizontal[offset:], out=expanded[:-offset])
    return expanded


def fine_reference(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    # Keep the original optical evidence in memory with its other calibration
    # data for the lifetime of the analyzer. The neighborhoods allow for jitter.
    colors, ridge = _fine_features(image)
    ink = abs(colors).max(axis=2).astype(np.uint8)
    return _neighborhood_max(ink, 4), _neighborhood_max(ridge.astype(np.uint8), 3)


def _interior(mask: np.ndarray, margin: int) -> np.ndarray:
    padded = np.pad(mask, margin)
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    width = 2 * margin + 1
    counts = integral[width:, width:] - integral[:-width, width:] - integral[width:, :-width] + integral[:-width, :-width]
    return counts == width * width


def _pale_strand(mask: np.ndarray, strength: np.ndarray):
    # Vote for a line independently of connected-component boundaries. A loose
    # strand can cross a plate edge or disappear for a few JPEG pixels.
    y, x = np.nonzero(mask)
    if len(x) < 30:
        return None
    best = None
    best_score = 0.0
    for angle in np.deg2rad(np.arange(0, 180, 3)):
        cosine, sine = np.cos(angle), np.sin(angle)
        across = y * cosine - x * sine
        bins = np.rint(across / 2).astype(int)
        first = bins.min()
        votes = np.bincount(bins - first)
        for offset in np.flatnonzero(votes >= 28):
            ids = np.flatnonzero(abs(across - 2 * (first + offset)) <= 1.8)
            along = x[ids] * cosine + y[ids] * sine
            order = np.argsort(along)
            ids, along = ids[order], along[order]
            for group in np.split(np.arange(len(ids)), np.flatnonzero(np.diff(along) > 5) + 1):
                if len(group) < 28:
                    continue
                span = along[group[-1]] - along[group[0]] + 1
                support = len(np.unique(np.rint(along[group])))
                if span < 40 or support < 0.62 * span:
                    continue
                points = ids[group]
                contrast = np.median(strength[y[points], x[points]])
                score = support * min(45, contrast)
                if contrast >= 15 and score > best_score:
                    best_score = score
                    best = len(points), (int(x[points].min()), int(y[points].min()),
                                         int(x[points].max()) + 1, int(y[points].max()) + 1)
    return best


def _fine_trace(image, matches, view, visible):
    if image.width < 480:
        return None
    by_pose = min(matches, key=lambda match: match.side_error)
    match = next((m for m in matches if view and m.reference.name == view.evidence["reference"]), by_pose)
    if match.side_error > 10:
        return None
    ref = match.reference
    color, ridge = _fine_features(image)
    rows = np.arange(360)
    if view and ref.name == view.evidence["reference"]:
        scale_to_fine = 360 / view.size[1]
        rear, front = (view.evidence[key] * scale_to_fine for key in ("rear_shift_px", "shift_px"))
        scale = 1 + (front - rear) / (2 * ref.depth)
        if scale <= 0:
            return None
        rows = np.rint(2 * ref.back + (rows - 2 * ref.back - rear) / scale).astype(int)
    valid_rows = (rows >= 0) & (rows < 360)
    source = rows.clip(0, 359)
    roi = np.asarray(Image.fromarray(visible).resize((640, 360), Image.Resampling.NEAREST)) & valid_rows[:, None]
    new_ridge = (ridge >= 10) & (ridge > 5 + match.gain * ref.fine_ridge[source])
    new_color = (abs(color - match.color_bias).max(axis=2) >= 20) & (ref.fine_ink[source] < 16)
    colored = roi & new_ridge & new_color
    for count, (left, top, right, bottom) in _clusters(colored, opening=False, minimum=14):
        span = max(right - left, bottom - top)
        if span >= 12 and count >= span and count >= 0.18 * (right - left) * (bottom - top):
            return count, (left, top, right, bottom)
    # Pale single strands can cast a narrow ridge against dark PEI. Demand an
    # isolated, elongated part of the ridge inside the plate, away from its lip.
    observed_plate = (roi & view.surface_mask((640, 360))) if view else roi
    interior = _interior(observed_plate, 18)
    pale = interior & new_ridge & (abs(color).max(axis=2) < 24)
    if pale.sum() > 0.04 * interior.sum():
        return None
    return _pale_strand(pale, ridge)


def review_material(frame: Frame, image: Image.Image, references: list[Reference],
                    initial: dict, view: BedView | None, basis: str) -> dict:
    if len(references) < 2 or np.ptp([r.back for r in references]) < 8:
        return initial
    matches = [match for ref in references if (match := _match_chamber(frame, ref)) is not None]
    original_reference = initial.get("evidence", {}).get("reference")
    same_chamber = any(m.reference.name == original_reference for m in matches)
    registered = view if same_chamber and view and view.evidence["fit"] <= 18 and view.evidence["rim_support"] >= 0.65 else None
    if not registered and (len(matches) < 2 or np.ptp([m.reference.back for m in matches]) < 8):
        if initial["status"] == "candidate" and not same_chamber:
            return {"status": "unavailable", "score": None, "reason": "The fixed camera landmarks cannot be verified"}
        return initial
    possible, distinct, dark, outside = _chamber_masks(frame, matches)
    blocked = int(np.count_nonzero(possible & (distinct | dark) & outside))
    minimum = max(35, int(0.08 * blocked))
    visible = possible & ~outside
    region = _material_region(frame, visible, distinct, minimum, registered)
    if region is None and not registered:
        region = _material_region(frame, visible, dark, minimum, None, dark_only=True)
    fine = False
    if region is None and minimum == 35:
        region = _fine_trace(image, matches, registered, visible)
        fine = region is not None
    if region is None:
        if initial["status"] == "candidate":
            reason = ("An obstruction crosses the visible foreground" if same_chamber and blocked >= 0.05 * possible.sum()
                      else "The foreground lacks support in the matching chamber views")
            return {"status": "unavailable", "score": None, "reason": reason}
        return initial
    count, (left, top, right, bottom) = region
    size = image.size
    height, width = (360, 640) if fine else frame.tone.shape
    horizontal, vertical = size[0] / width, size[1] / height
    native = [round(left * horizontal), round(top * vertical), round(right * horizontal), round(bottom * vertical)]
    if initial["status"] == "candidate" and same_chamber:
        for x0, y0, x1, y1 in initial["evidence"]["regions"]:
            overlap = max(0, min(x1, native[2]) - max(x0, native[0])) * max(0, min(y1, native[3]) - max(y0, native[1]))
            if overlap >= 0.5 * min((x1 - x0) * (y1 - y0), (native[2] - native[0]) * (native[3] - native[1])):
                return initial
    evidence = dict(registered.evidence) if registered is not None else {}
    evidence.update(basis=basis, signal="filament trace" if fine else "localized material", regions=[native],
                    matching_empty_poses=[m.reference.name for m in matches], material_pixels=count)
    return {"status": "candidate", "score": round(count / (int(possible.sum()) * (4 if fine else 1)), 5), "evidence": evidence,
            "reason": "A localized object differs from the calibrated empty chamber"}
