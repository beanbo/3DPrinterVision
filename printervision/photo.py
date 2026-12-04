"""Positive material evidence in fixed-camera stills that have no height telemetry."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .geometry import BedView, _clusters
from .matte_surface import broad_matte_region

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


def _anchor_blocks(cabinet):
    if cabinet:
        # Back-wall slot, upright and side panels. The gantry can be parked in a
        # different position even though the fixed camera sees the same cabinet.
        for row, y in enumerate(range(52, 125, 12)):
            for column, x in enumerate(range(8, 280, 30)):
                yield row, column, np.s_[y:y + 22:2, x:x + 36:2]
        return
    for row, (top, bottom) in enumerate(((6, 28), (29, 52), (54, 78), (82, 104))):
        bands = ((8, 84), (117, 193), (231, 308)) if row < 3 else ((8, 48), None, (274, 308))
        for column, bounds in enumerate(bands):
            if bounds is not None:
                yield row, column, np.s_[top:bottom:2, bounds[0]:bounds[1]:2]


_SIDE_COLUMNS = (11, 42, 73, 222, 253, 284)
_SIDE_AREAS = tuple(np.s_[y:y + 13:2, x:x + 23:2] for y in range(80, 159, 14) for x in _SIDE_COLUMNS)


def _match_chamber(frame: Frame, reference: Reference, *, cabinet: bool = False) -> ChamberMatch | None:
    accepted = []
    rows, columns = set(), set()
    for row, column, area in _anchor_blocks(cabinet):
        used = ~reference.mask[area].ravel() if cabinet else slice(None)
        if cabinet and np.mean(used) < 0.85:
            continue
        old = reference.frame.tone[area].ravel()[used]
        new = frame.tone[area].ravel()[used]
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
        accepted.append((old, new, reference.frame.chroma[area].reshape(-1, 2)[used],
                         frame.chroma[area].reshape(-1, 2)[used], gain))
        rows.add(row)
        columns.add(column)
    if len(accepted) < 4 or len(rows) < 2 or len(columns) < 2:
        return None
    if cabinet and (max(rows) - min(rows) < 2 or max(columns) - min(columns) < 3):
        return None
    gain = float(np.median([anchor[-1] for anchor in accepted]))
    levels = np.concatenate([new - gain * old for old, new, _, _, _ in accepted])
    colors = np.vstack([current - gain * empty for _, _, empty, current, _ in accepted])
    offset = float(np.median(levels))
    residual = abs(frame.tone - gain * reference.frame.tone - offset)
    # Lower side panels and the adjacent margins change as the bed moves.
    # Use distributed tiles so a part occluding one side cannot select the pose.
    tiles = [residual[area] for area in _SIDE_AREAS]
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


def _outside_chamber(frame: Frame, matches: list[ChamberMatch]) -> np.ndarray:
    votes = np.zeros(frame.tone.shape, np.uint8)
    reduced = np.dstack((frame.tone, frame.chroma))[::2, ::2]
    edges = np.zeros(reduced.shape[:2], dtype=bool)
    padded = np.pad(reduced, ((1, 1), (1, 1), (0, 0)), mode="edge")
    for gradient in (abs(padded[2:, 1:-1] - padded[:-2, 1:-1]), abs(padded[1:-1, 2:] - padded[1:-1, :-2])):
        edges |= (gradient[:, :, 0] > 29) | (gradient[:, :, 1:].max(axis=2) > 20)
    for match in matches:
        ref = match.reference.frame
        expected = match.gain * ref.tone + match.offset
        residual = abs(frame.chroma - match.gain * ref.chroma - match.color_bias).max(axis=2)
        votes += _outside_occlusion((abs(frame.tone - expected) > 20) | (residual > 22), edges)
    return votes > len(matches) / 2


def _visible_poses(frame: Frame, matches: list[ChamberMatch], outside: np.ndarray) -> list[ChamberMatch]:
    # An arm can hide one whole side. Its appearance carries no information
    # about the bed height; compare the surviving side-panel tiles instead.
    usable = [(i, area, ~outside[area]) for i, area in enumerate(_SIDE_AREAS) if outside[area].mean() <= 0.25]
    if not 6 <= len(usable) <= len(_SIDE_AREAS) - 4:
        return matches
    rows = {i // len(_SIDE_COLUMNS) for i, _, _ in usable}
    columns = {i % len(_SIDE_COLUMNS) for i, _, _ in usable}
    if len(rows) < 3 or len(columns) < 2:
        return matches
    ranked = []
    for match in matches:
        residual = abs(frame.tone - match.gain * match.reference.frame.tone - match.offset)
        errors = [np.median(residual[area][valid]) for _, area, valid in usable]
        side_error = float(np.median(errors) + 0.4 * np.quantile(errors, 0.7))
        ranked.append(replace(match, side_error=side_error))
    return ranked


def _chamber_masks(frame: Frame, matches: list[ChamberMatch]):
    upper = np.full_like(frame.tone, -np.inf)
    lower = np.full_like(frame.tone, np.inf)
    color_distance = np.full_like(frame.tone, np.inf)
    saturation = np.full_like(frame.tone, np.inf)
    exposed = np.zeros(frame.tone.shape, dtype=bool)
    cutoff = min(m.side_error for m in matches) + 7
    nearby = [m for m in matches if m.side_error <= cutoff]
    for match in nearby:
        ref = match.reference.frame
        expected = match.gain * ref.tone + match.offset
        residual = abs(frame.chroma - match.gain * ref.chroma - match.color_bias).max(axis=2)
        exposed |= match.reference.mask & (abs(frame.tone - expected) < 15) & (residual < 14)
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
    return possible, distinct, dark, exposed


def _separate_obstruction(frame: Frame, visible: np.ndarray, outside: np.ndarray, signal: np.ndarray):
    # A fringe that continues the colour of the exterior surface is poor
    # evidence of a separate part. Sample the interior of the obstruction so
    # that a translucent part at the contact edge can still be resolved.
    y, x = np.nonzero(visible & signal & _neighborhood_max(outside, 8))
    if not len(y):
        return visible
    colors = np.dstack((frame.tone, frame.chroma))
    current = colors[y, x]
    same = np.zeros(len(y), dtype=bool)
    interior = _interior(outside, 2)
    for dy in range(-8, 9, 2):
        for dx in range(-8, 9, 2):
            rows, cols = (y + dy).clip(0, visible.shape[0] - 1), (x + dx).clip(0, visible.shape[1] - 1)
            delta = abs(current - colors[rows, cols])
            same |= interior[rows, cols] & (delta[:, 0] < 24) & (delta[:, 1:].max(axis=1) < 14)
    separated = visible.copy()
    separated[y[same], x[same]] = False
    return separated


def _material_regions(frame: Frame, visible: np.ndarray, signal: np.ndarray, minimum: int, view: BedView | None,
                      dark_only: bool = False, exposed: np.ndarray | None = None,
                      corroborating: np.ndarray | None = None, interior: np.ndarray | None = None):
    foreground = visible & (view.foreground if view else signal)
    background = view.exposed if view else exposed
    colors = np.dstack((frame.tone, frame.chroma)) if background is not None else None
    component_minimum = 18 if view and minimum == 35 else minimum
    for count, box in _clusters(foreground, minimum=component_minimum):
        left, top, right, bottom = box
        if min(right - left, bottom - top) < 4:
            continue
        area = np.s_[top:bottom, left:right]
        if corroborating is not None and np.count_nonzero(corroborating[area] & foreground[area]) < max(12, 0.15 * count):
            continue
        if interior is not None and np.count_nonzero(interior[area] & foreground[area]) < max(6, 0.1 * count):
            continue
        if dark_only:
            height, width = visible.shape
            if left < 4 or top < 4 or right + 4 > width or bottom + 4 > height:
                continue
            surroundings = (frame.tone[top - 4:top, left:right], frame.tone[bottom:bottom + 4, left:right],
                            frame.tone[top:bottom, left - 4:left], frame.tone[top:bottom, right:right + 4])
            part = frame.tone[area][foreground[area]]
            if min(np.median(side) for side in surroundings) - np.median(part) < 25:
                continue
        if background is not None:
            # A small area can disappear into a whole-sheet score. Compare its
            # appearance with calibrated, exposed pixels immediately around it.
            ring = np.s_[max(0, top - 4):bottom + 4, max(0, left - 4):right + 4]
            bare = background[ring]
            if np.count_nonzero(bare) < max(16, 0.12 * count) or (right - left) * (bottom - top) >= 6 * count:
                continue
            contrast = np.median(colors[area][foreground[area]], axis=0) - np.median(colors[ring][bare], axis=0)
            if count < minimum or abs(contrast).max() < 27:
                # The calibrated foreground can consist of just a few dark side
                # walls when a black part and the sheet have the same top colour.
                inside = left >= 4 and top >= 4 and right + 4 < visible.shape[1] and bottom + 4 < visible.shape[0]
                if view is None or not inside or contrast[0] > -18 or bare.sum() < 24:
                    continue
        yield count, box


def _material_region(*args, **kwargs):
    return next(_material_regions(*args, **kwargs), None)


def _agrees_with_region(box, earlier, size, shape):
    # Reusing a prior broad hand box would defeat the local material check.
    # The independently measured patch must line up in both position and size.
    scale_x, scale_y = size[0] / shape[1], size[1] / shape[0]
    left, top, right, bottom = [v * (scale_y if i % 2 else scale_x) for i, v in enumerate(box)]
    area = (right - left) * (bottom - top)
    for x0, y0, x1, y1 in earlier:
        shared = max(0, min(right, x1) - max(left, x0)) * max(0, min(bottom, y1) - max(top, y0))
        union = area + (x1 - x0) * (y1 - y0) - shared
        if shared >= 0.65 * union:
            return True
    return False


def _other_material_regions(frame: Frame, foreground: np.ndarray, bare: np.ndarray, primary, corroborating, interior):
    """Localize other separately supported patches of the same visible material."""
    count, (left, top, right, bottom) = primary
    colors = np.dstack((frame.tone, frame.chroma))
    first = np.s_[top:bottom, left:right]
    pixels = colors[first][foreground[first]]
    if len(pixels) < 35:
        return []
    color = np.median(pixels, axis=0)
    boxes = []
    for mass, box in _clusters(foreground, minimum=max(35, count // 3)):
        x0, y0, x1, y1 = box
        if x0 < right and left < x1 and y0 < bottom and top < y1:
            continue
        if min(x1 - x0, y1 - y0) < 4 or (x1 - x0) * (y1 - y0) > 4 * mass:
            continue
        area = np.s_[y0:y1, x0:x1]
        if corroborating is not None and np.count_nonzero(corroborating[area] & foreground[area]) < max(12, 0.15 * mass):
            continue
        if interior is not None and np.count_nonzero(interior[area] & foreground[area]) < max(6, 0.1 * mass):
            continue
        patch = np.median(colors[area][foreground[area]], axis=0)
        if abs(patch[0] - color[0]) > 25 or abs(patch[1:] - color[1:]).max() > 14:
            continue
        ring = np.s_[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4]
        background = colors[ring][bare[ring]]
        if len(background) >= max(20, 0.12 * mass) and abs(patch - np.median(background, axis=0)).max() >= 27:
            boxes.append(box)
            if len(boxes) == 3:
                break
    return boxes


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


def _same_local_pigment(previous: BedView, color: np.ndarray, selected: np.ndarray, box, bias) -> bool:
    """Compare the hue of newly measured strand pixels with earlier material at that location."""
    if np.count_nonzero(previous.exposed) < 60:
        return False
    left, top, right, bottom = box
    y, x = np.nonzero(selected[top:bottom, left:right])
    y, x = top + y, left + x
    if not len(x):
        return False
    ink = color[y, x] - bias
    intensity = np.linalg.norm(ink, axis=1)
    height, width = previous.pigment.shape
    old_y, old_x = y * height // selected.shape[0], x * width // selected.shape[1]
    old_bias = np.median(previous.chroma[previous.exposed], axis=0)
    supported = np.zeros(len(x), bool)
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            rows, cols = (old_y + dy).clip(0, height - 1), (old_x + dx).clip(0, width - 1)
            earlier = previous.chroma[rows, cols] - old_bias
            old_intensity = np.linalg.norm(earlier, axis=1)
            agreement = (ink * earlier).sum(axis=1)
            supported |= (previous.pigment[rows, cols] & (intensity >= 20) & (old_intensity >= 15)
                          & (agreement >= 0.85 * intensity * old_intensity))
    return np.count_nonzero(supported) >= max(12, 0.4 * len(x))


def _fine_trace(image, matches, view, visible, *, previous_material: BedView | None = None):
    if image.width < 480:
        return None
    by_pose = min(matches, key=lambda match: match.side_error)
    if previous_material is not None:
        # The caller verified consecutive images, the stationary pose and job.
        # A current coloured ridge still has to coincide with earlier pigment.
        if (previous_material.size != image.size or previous_material.evidence.get("signal") != "pigment"
                or previous_material.evidence["fit"] > 18 or previous_material.evidence["rim_support"] < 0.65):
            return None
        view = previous_material
        match = next((m for m in matches if m.reference.name == view.evidence["reference"]), None)
        if match is None:
            return None
    else:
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
    if previous_material is not None:
        roi &= previous_material.surface_mask((640, 360))
    new_ridge = (ridge >= 10) & (ridge > 5 + match.gain * ref.fine_ridge[source])
    new_color = (abs(color - match.color_bias).max(axis=2) >= 20) & (ref.fine_ink[source] < 16)
    colored = roi & new_ridge & new_color
    for count, (left, top, right, bottom) in _clusters(colored, opening=False, minimum=14):
        span = max(right - left, bottom - top)
        if span >= 12 and count >= span and count >= 0.18 * (right - left) * (bottom - top):
            if previous_material is not None:
                if (span < 24 or 2 * min(right - left, bottom - top) > span
                        or not _same_local_pigment(previous_material, color, colored,
                                                   (left, top, right, bottom), match.color_bias)):
                    continue
            return count, (left, top, right, bottom)
    if previous_material is not None:
        return None
    # Pale single strands can cast a narrow ridge against dark PEI. Demand an
    # isolated, elongated part of the ridge inside the plate, away from its lip.
    observed_plate = (roi & view.surface_mask((640, 360))) if view else roi
    interior = _interior(observed_plate, 18)
    pale = interior & new_ridge & (abs(color).max(axis=2) < 24)
    if pale.sum() > 0.04 * interior.sum():
        return None
    return _pale_strand(pale, ridge)


def review_broad_surface(frame, image, references, basis):
    # A broad part covers some of the lower side landmarks. Use the fixed
    # cabinet to select empty sheets before measuring the surface itself.
    matches = [match for ref in references if ref.inspection_pose is None
               and (match := _match_chamber(frame, ref, cabinet=True)) is not None]
    result = broad_matte_region(image, matches)
    if result is None:
        return None
    count, bounds, bands, references_used = result
    box = [round(v * (image.height/180 if i % 2 else image.width/320)) for i, v in enumerate(bounds)]
    return {"status": "candidate", "score": round(count / (320*180), 5),
            "reason": "The matte surface interrupts the measured plate grain along two visible boundaries",
            "evidence": {"basis": basis, "signal": "matte surface", "regions": [box],
                         "supported_bands": bands, "material_pixels": count, "matching_empty_poses": references_used}}


def review_material(frame: Frame, image: Image.Image, references: list[Reference],
                    initial: dict, view: BedView | None, basis: str, previous_stationary: BedView | None = None) -> dict:
    if len(references) < 2 or np.ptp([r.back for r in references]) < 8:
        return initial
    matches = [match for ref in references if (match := _match_chamber(frame, ref)) is not None]
    original_reference = initial.get("evidence", {}).get("reference")
    good_rim = view is not None and view.evidence["fit"] <= 18 and view.evidence["rim_support"] >= 0.65
    primary = {m.reference.name for m in matches}
    used_cabinet = False
    if not (good_rim and original_reference in primary) and (len(matches) < 2 or np.ptp([m.reference.back for m in matches]) < 8):
        matches.extend(match for ref in references if ref.name not in primary
                       and (match := _match_chamber(frame, ref, cabinet=True)) is not None)
        used_cabinet = len(matches) > len(primary)
    same_chamber = any(m.reference.name == original_reference for m in matches)
    registered = view if same_chamber and good_rim else None
    if not registered and (len(matches) < 2 or np.ptp([m.reference.back for m in matches]) < 8):
        broad = review_broad_surface(frame, image, references, basis)
        if broad is not None:
            return broad
        if initial["status"] == "candidate" and not same_chamber:
            return {"status": "unavailable", "score": None, "reason": "The fixed camera landmarks cannot be verified"}
        return initial
    outside = _outside_chamber(frame, matches)
    matches = _visible_poses(frame, matches, outside)
    possible, distinct, dark, exposed = _chamber_masks(frame, matches)
    blocked = int(np.count_nonzero(possible & (distinct | dark) & outside))
    minimum = max(35, int(0.08 * blocked))
    visible = possible & ~outside
    measured = visible
    interior = None
    if minimum > 35:
        signals = distinct | dark
        if registered is not None:
            signals |= registered.foreground
        measured = _separate_obstruction(frame, visible, outside, signals)
        interior = visible & ~_neighborhood_max(outside, 4)
    # Cabinet landmarks establish the camera, not which sheet is installed.
    # If the plate rim registered against a different sample, a bright legend
    # that it explains cannot by itself establish an object.
    corroborating = view.foreground if used_cabinet and good_rim and not same_chamber else None
    region = _material_region(frame, measured, distinct, minimum, registered,
                              corroborating=corroborating, interior=interior)
    bright_region = region is not None and registered is None
    beside_obstruction = False
    if region is None and not registered:
        region = _material_region(frame, measured, dark, minimum, None, dark_only=True,
                                  corroborating=corroborating, interior=interior)
    if region is None and minimum > 35 and min(m.side_error for m in matches) <= 12:
        # A part can remain visible beside a much larger hand. Require a core
        # separated from the uncertain obstruction edge and contrast with nearby
        # exposed plate. The hand's total area cannot erase this local evidence.
        region = _material_region(frame, measured, distinct, 35, None, exposed=visible & exposed,
                                  corroborating=corroborating, interior=interior)
        if region:
            bright_region, beside_obstruction, registered = True, True, None
    if region is None and minimum > 35 and registered and initial["status"] == "candidate":
        # A small protrusion may have little space between it and the hand. Its
        # own current contrast against exposed plate and the registered surface
        # must independently localize the same patch.
        candidates = _material_regions(frame, measured, distinct, 35, None, exposed=visible & exposed,
                                       corroborating=registered.foreground)
        region = next((part for part in candidates if _agrees_with_region(
            part[1], initial["evidence"]["regions"], image.size, frame.tone.shape)), None)
        if region:
            bright_region, beside_obstruction, registered = True, True, None
    fine = False
    continued = False
    if region is None and minimum == 35:
        fine_area = visible if corroborating is None else visible & _neighborhood_max(corroborating, 2)
        region = _fine_trace(image, matches, registered, fine_area)
        if region is None and previous_stationary is not None:
            region = _fine_trace(image, matches, None, visible, previous_material=previous_stationary)
            if region:
                registered, continued = None, True
        fine = region is not None
    if region is None:
        broad = review_broad_surface(frame, image, references, basis)
        if broad is not None:
            return broad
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
    if initial["status"] == "candidate" and same_chamber and minimum == 35:
        for x0, y0, x1, y1 in initial["evidence"]["regions"]:
            overlap = max(0, min(x1, native[2]) - max(x0, native[0])) * max(0, min(y1, native[3]) - max(y0, native[1]))
            earlier_area = (x1 - x0) * (y1 - y0)
            measured_area = (native[2] - native[0]) * (native[3] - native[1])
            if overlap >= 0.5 * min(earlier_area, measured_area) and overlap >= 0.15 * earlier_area:
                return initial
    boxes = [native]
    if bright_region:
        others = _other_material_regions(frame, measured & distinct, visible & exposed, region, corroborating, interior)
        boxes += [[round(x0 * horizontal), round(y0 * vertical), round(x1 * horizontal), round(y1 * vertical)]
                  for x0, y0, x1, y1 in others]
    evidence = dict(registered.evidence) if registered is not None else {}
    evidence.update(basis=basis, signal="filament trace" if fine else "localized material", regions=boxes,
                    matching_empty_poses=[m.reference.name for m in matches], material_pixels=count)
    if used_cabinet:
        evidence["cabinet_landmarks"] = True
    if beside_obstruction:
        evidence["visible_beside_obstruction"] = True
    if continued:
        evidence.update(confirmed_by_previous_pigment=True, previous_reference=previous_stationary.evidence["reference"])
    return {"status": "candidate", "score": round(count / (int(possible.sum()) * (4 if fine else 1)), 5), "evidence": evidence,
            "reason": "A localized object differs from the calibrated empty chamber"}
