"""CPU-only foreground model calibrated on verified empty CC2 build plates."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .clearance import (
    InspectionSample, _sensor_levels, aligned_inspection_image, check_native_surface, inspection_sample, native_confirmation,
)
from .deposit import BareSheet, measured_deposits
from .geometry import BedView, _clusters
from .illumination import explained_lighting, remove_lighting_regions
from .matte_surface import reference_grain
from .photo import _interior, fine_reference, review_broad_surface, review_material
from .plate_alignment import align_plate, explains_foreground, explains_trace, pale_regions, parked_material
from .print_material import _half, _native_image, _reference_rows, _texture_detail, explained_regions, plausible_coating_grain, visible_print_material
from .telemetry import active_print, coordinates, fresh, idle


SIZE = (320, 180)
PROFILE = np.arange(-4, 5)


@dataclass(frozen=True)
class Frame:
    tone: np.ndarray
    chroma: np.ndarray
    mark: float | None


@dataclass(frozen=True)
class Reference:
    name: str
    frame: Frame
    rows: np.ndarray
    mask: np.ndarray
    markings: np.ndarray
    sampled_rows: np.ndarray
    sampled_cols: np.ndarray
    rim_y: np.ndarray
    rim_x: np.ndarray
    rim_profiles: np.ndarray
    polygon: np.ndarray
    back: int
    depth: int
    z_range: tuple[float, float] | None
    full_bed: bool
    inspection_pose: tuple[float, float, float] | None
    empty_chroma: tuple[np.ndarray, ...]
    fine_ink: np.ndarray
    fine_ridge: np.ndarray
    inspection_samples: tuple[InspectionSample, ...]
    native_levels: np.ndarray
    surface_grain: np.ndarray


def _frame(image: Image.Image) -> Frame:
    rgb = image.convert("RGB").resize(SIZE, Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(1.1))
    pixels = np.asarray(rgb, dtype=np.float32)
    tone = np.asarray(rgb.convert("L"), dtype=np.float32)
    chroma = pixels[:, :, [0, 2]] - pixels[:, :, [1]]
    yy, xx = np.nonzero(tone[132:, 64:185] > 165)
    # The wide white print at the front of the textured plate moves with bed height.
    diagonal = yy + 132 + (xx + 64) * 0.24
    mark = float(np.median(diagonal)) if len(diagonal) > 250 and np.ptp(xx) > 55 else None
    return Frame(tone, chroma, mark)


def _profiles(tone: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    levels = tone[ys[:, None] + PROFILE, xs[:, None]]
    centered = levels - levels.mean(axis=1, keepdims=True)
    return centered / np.maximum(8, np.linalg.norm(centered, axis=1, keepdims=True))


def _rim_samples(tone: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Search close to both visible boundaries for repeatable vertical edge profiles.
    ys, xs = [], []
    for x in range(6, SIZE[0] - 6, 8):
        column = np.flatnonzero(mask[:, x])
        if not len(column):
            continue
        for boundary in (column[0], column[-1]):
            if not 6 <= boundary < SIZE[1] - 6:
                continue
            band = np.arange(max(5, boundary - 6), min(SIZE[1] - 5, boundary + 7))
            contrast = abs(tone[band + 2, x] - tone[band - 2, x])
            index = np.argmax(contrast)
            if contrast[index] >= 7:
                ys.append(band[index])
                xs.append(x)
    return np.asarray(ys, dtype=int), np.asarray(xs, dtype=int)


def _reference(path: Path, item: dict) -> Reference:
    full_bed = item.get("full_bed", False)
    if type(full_bed) is not bool:
        raise ValueError(f"Invalid full_bed flag: {item['file']}")
    with Image.open(path / item["file"]) as image:
        width, height = image.size
        points = [(round(x * SIZE[0] / width), round(y * SIZE[1] / height)) for x, y in item["polygon"]]
        frame = _frame(image)
        ink, ridge = fine_reference(image)
        native = _native_image(image)
        native_levels = _sensor_levels(native)
        grain = reference_grain(native)
        inspection_samples = [inspection_sample(image)] if full_bed else []
    mask = Image.new("L", SIZE)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    rows, cols = np.nonzero(np.asarray(mask))
    if len(rows) < 1440:
        raise ValueError(f"Reference region is too small: {item['file']}")
    sampled = (rows % 4 == 0) & (cols % 4 == 0)
    mask = np.asarray(mask, dtype=bool)
    bright = Image.fromarray(((frame.tone > 145) & mask).astype(np.uint8))
    markings = np.asarray(bright.filter(ImageFilter.MaxFilter(13)), dtype=bool)
    rim_y, rim_x = _rim_samples(frame.tone, mask)
    limits = item.get("z_range")
    if limits is not None:
        if (not isinstance(limits, list) or len(limits) != 2 or
                not all(type(v) in (float, int) and math.isfinite(v) for v in limits) or limits[0] > limits[1]):
            raise ValueError(f"Invalid z_range: {item['file']}")
        limits = tuple(limits)
    pose = item.get("inspection_pose")
    if pose is not None:
        if (not isinstance(pose, list) or len(pose) != 3 or
                not all(type(v) in (float, int) and math.isfinite(v) for v in pose)):
            raise ValueError(f"Invalid inspection_pose: {item['file']}")
        pose = tuple(pose)
    sample_names = item.get("empty_chroma_samples", [])
    if not isinstance(sample_names, list) or not all(isinstance(s, str) and Path(s).name == s for s in sample_names):
        raise ValueError(f"Invalid empty_chroma_samples: {item['file']}")
    extra = []
    for name in sample_names:
        if not full_bed or pose is None:
            raise ValueError("Empty chroma samples require a surveyed inspection pose")
        with Image.open(path / name) as sample_image:
            if sample_image.size != (width, height):
                raise ValueError(f"Chroma sample dimensions differ: {name}")
            sample = _frame(sample_image)
            inspection_samples.append(inspection_sample(sample_image))
        change = sample.tone - frame.tone
        bias = np.median(change[mask])
        carriage = change[25:81]
        if (abs(bias) > 12 or np.quantile(abs(change[mask] - bias), 0.97) > 12
                or np.mean(abs(carriage - np.median(carriage)) > 22) > 0.07):
            raise ValueError(f"Chroma sample does not match the empty inspection view: {name}")
        extra.append(sample.chroma)
    return Reference(item["file"], frame, rows, mask, markings, rows[sampled], cols[sampled],
                     rim_y, rim_x, _profiles(frame.tone, rim_y, rim_x), np.asarray(points),
                     int(rows.min()), max(1, int(np.ptp(rows))), limits, full_bed, pose, tuple(extra),
                     ink, ridge, tuple(inspection_samples), native_levels, grain)


def _project(rows: np.ndarray, reference: Reference, back: int, front: int) -> np.ndarray:
    # Perspective makes the near edge travel farther in the image than the far edge.
    return rows + np.rint(back + (front - back) * (rows - reference.back) / reference.depth).astype(int)


def _align(frame: Frame, reference: Reference) -> tuple[float, int, int, float]:
    rows, cols = reference.sampled_rows, reference.sampled_cols
    best = (float("inf"), 0, 0, 0.0)
    anchored = frame.mark is not None and reference.frame.mark is not None
    if anchored:
        predicted = round(frame.mark - reference.frame.mark)
        fronts = range(predicted - 2, predicted + 3, 2)
    else:
        fronts = (-8, -4, 0, 4, 8)
    for front in fronts:
        for back in {0, round(front * 0.3), round(front * 0.6)}:
            moved = _project(rows, reference, back, front)
            visible = (moved >= 0) & (moved < SIZE[1])
            if visible.mean() < 0.6:
                continue
            rr, yy, xx = rows[visible], moved[visible], cols[visible]
            expected, actual = reference.frame.tone[rr, xx], frame.tone[yy, xx]
            exposure = np.median(actual - expected)
            if abs(exposure) > 55:
                continue
            errors = np.abs(actual - expected - exposure)
            rim_y = _project(reference.rim_y, reference, back, front)
            use = (rim_y >= 4) & (rim_y < SIZE[1] - 4)
            support = 0.0
            if np.count_nonzero(use) >= 5:
                profiles = _profiles(frame.tone, rim_y[use], reference.rim_x[use])
                support = float(np.mean((profiles * reference.rim_profiles[use]).sum(axis=1) > 0.7))
            cost = float(np.median(errors) + 0.20 * np.quantile(errors, 0.72) + 0.05 * abs(exposure)
                         + 0.08 * (abs(front) + abs(back)) + 8 * (1 - support))
            if cost < best[0]:
                best = (cost, back, front, support)
    return best


def _reject_pei_speckles(pigment, chroma_error, luma_delta, actual_colors, bias, reference, rows, cols):
    """Weak, isoluminant colour is ambiguous when the same PEI grain is present nearby."""
    weak = np.flatnonzero(pigment & (abs(luma_delta) <= 12) & (chroma_error <= 35))
    if not len(weak):
        return
    sample_rows, sample_cols = rows[weak], cols[weak]
    target = actual_colors[weak] - bias
    explained = np.zeros(len(weak), dtype=bool)
    for dy in range(-2, 3):
        y = np.clip(sample_rows + dy, 0, SIZE[1] - 1)
        for dx in range(-2, 3):
            x = np.clip(sample_cols + dx, 0, SIZE[0] - 1)
            distance = abs(reference.frame.chroma[y, x] - target).max(axis=1)
            explained |= reference.mask[y, x] & (distance <= 13)
    pigment[weak[explained]] = False


def confirm_thin_trace(result: dict, current: BedView, previous: BedView) -> dict:
    """Recover a thin, freshly visible sliver at the edge of a previously measured part."""
    if (result["status"] != "unavailable" or previous.evidence.get("signal") != "pigment"
            or current.size != previous.size or current.evidence["reference"] != previous.evidence["reference"]):
        return result
    sx, sy = SIZE[0] / current.size[0], SIZE[1] / current.size[1]
    for x0, y0, x1, y1 in previous.evidence["regions"]:
        left, top = max(0, round(x0 * sx)), max(0, round(y0 * sy))
        right, bottom = min(SIZE[0], round(x1 * sx)), min(SIZE[1], round(y1 * sy))
        prior_box = np.s_[top:bottom, left:right]
        old_ink = previous.chroma[prior_box][previous.pigment[prior_box]]
        if len(old_ink) < 12:
            continue
        left, top = max(0, left - 5), max(0, top - 5)
        crop = np.s_[top:min(SIZE[1], bottom + 5), left:min(SIZE[0], right + 5)]
        matches = current.pigment[crop] & (abs(current.chroma[crop] - np.median(old_ink, axis=0)).max(axis=2) <= 18)
        for count, (x0, y0, x1, y1) in _clusters(matches, opening=False, minimum=4):
            if max(x1 - x0, y1 - y0) < 4:
                continue
            box = [round((left + x0) / sx), round((top + y0) / sy),
                   round((left + x1) / sx), round((top + y1) / sy)]
            current.evidence.update(signal="continuing pigment", regions=[box], trace_pixels=count)
            return {**result, "status": "candidate", "score": round(count / current.evidence["surface_pixels"], 5),
                    "reason": "A visible trace matches the preceding part in colour and position"}
    return result


class BedModel:
    """Robust plate registration followed by thresholded contiguous foreground residuals."""

    def __init__(self, calibration_dir: Path):
        self.calibration_dir = Path(calibration_dir)
        items = json.loads((self.calibration_dir / "refs.json").read_text(encoding="utf-8-sig"))
        self.references = [_reference(self.calibration_dir, item) for item in items]
        if not self.references:
            raise ValueError("No verified empty plate references")
        self.bare_sheets = [(ref, sheet) for ref in self.references
                            if ref.inspection_pose is not None and (sheet := BareSheet.from_reference(ref)) is not None]
        self.lighting_surfaces = []
        appearance = self.calibration_dir / "appearance-views.json"
        if appearance.is_file():
            groups = json.loads(appearance.read_text(encoding="utf-8-sig"))
            if not isinstance(groups, list) or not all(isinstance(item, dict) for item in groups):
                raise ValueError("Invalid appearance view list")
            for item in groups:
                ref, observed = self._appearance_reference(item)
                if "material_polygon" in item:
                    bare = BareSheet.from_reference(ref, item["material_polygon"])
                    self.bare_sheets.append((ref, replace(bare, surface=bare.surface & observed)))
                else:
                    self.lighting_surfaces.append((ref, ref.mask.repeat(2, 0).repeat(2, 1) & observed))
        surfaces = self.calibration_dir / "photo-surfaces.json"
        self.photo_surfaces = []
        if surfaces.exists():
            for item in json.loads(surfaces.read_text(encoding="utf-8-sig")):
                # Surface samples describe appearance in a still and carry no clearance authority.
                self.photo_surfaces.append(_reference(self.calibration_dir, {"file": item["file"], "polygon": item["polygon"]}))
        # Defaults are fixed for the trial. Predicted labels never retrain the reference model.
        self.threshold = 0.020
        settings = self.calibration_dir / "model.json"
        if settings.exists():
            self.threshold = float(json.loads(settings.read_text(encoding="utf-8-sig")).get("threshold", self.threshold))
        if not 0 < self.threshold <= 1:
            raise ValueError("Occupancy threshold must be in (0, 1]")

    def _appearance_reference(self, item):
        names = item.get("empty_visits")
        if not isinstance(names, list) or not names:
            raise ValueError("An appearance reference needs a second bare visit")
        names = [item["file"], *names]
        if any(not isinstance(n, str) or Path(n).name != n or not n for n in names) or len(set(names)) != len(names):
            raise ValueError("Invalid appearance visit filenames")
        # These views only establish local material and illumination. Their
        # polygon is deliberately separate from the surveyed clearance area.
        reference = _reference(self.calibration_dir, {"file": names[0], "polygon": item["polygon"]})
        samples = []
        seen = set()
        observed = np.ones((360, 640), dtype=bool)
        for name in names:
            with Image.open(self.calibration_dir/name) as image:
                if image.size != (640, 360):
                    raise ValueError("Appearance visits need native 640 x 360 exposures")
                rgb = image.convert("RGB")
            sample = inspection_sample(rgb)
            fingerprint = hashlib.sha256(sample.rgb.tobytes()).digest()
            if fingerprint in seen:
                raise ValueError("An appearance visit repeats the same image")
            seen.add(fingerprint)
            if samples:
                geometry = align_plate(reference, _align(_frame(rgb), reference), _texture_detail(_half(sample.levels[:, :, 0])))
                if geometry is None:
                    raise ValueError(f"Appearance visit cannot be registered to the measured sheet: {name}")
                vertices = geometry.camera_points(reference.polygon[:, 0], reference.polygon[:, 1])
                if np.max(abs(vertices-reference.polygon)) > 2:
                    raise ValueError(f"Appearance visits must show the same plate position: {name}")
                sample = inspection_sample(geometry.rectify(rgb))
                observed &= np.asarray(geometry.rectify(Image.new("L", rgb.size, 255))) == 255
            samples.append(sample)
        return replace(reference, inspection_samples=tuple(samples)), observed

    def _match(self, frame: Frame, z: float | None, homed_pose: tuple | None):
        candidates = []
        photo_matches = []
        for ref in self.references:
            if ref.inspection_pose is not None and (homed_pose is None or math.dist(ref.inspection_pose, homed_pose) > 0.5):
                continue
            registration = _align(frame, ref)
            matches_z = ref.z_range is None or (type(z) in (int, float) and ref.z_range[0] <= z <= ref.z_range[1])
            # At transitions telemetry can lead or lag the JPEG. A strong optical match
            # can still locate a visible part, but cannot certify clearance at another pose.
            if matches_z or (registration[0] <= 18 and registration[3] >= 0.65):
                candidates.append((registration[0] + (0 if matches_z else 4), registration, ref, matches_z))
            elif z is None and registration[0] <= 35 and registration[3] >= 0.75:
                # Journal stills lack synchronized Z. With objects on the plate its
                # interior may differ considerably while the rim and parked carriage match.
                delta = frame.tone[18:79, 8:309:3] - ref.frame.tone[18:79, 8:309:3]
                bias = np.median(delta)
                if abs(bias) <= 16 and np.quantile(abs(delta - bias), 0.90) <= 10:
                    photo_matches.append((registration[0], registration, ref, False))
        best = min(candidates, key=lambda entry: entry[0], default=None)
        photo = min(photo_matches, key=lambda entry: entry[0], default=None)
        return best, photo

    def _compare(self, frame: Frame, size: tuple[int, int], reference: Reference,
                 registration: tuple) -> tuple[dict, BedView | None]:
        cost, back, front, support = registration
        if cost > 35 and (support < 0.4 or cost > 48):
            return {"status": "unavailable", "score": None, "reason": "The bed does not match a calibrated view",
                    "evidence": {"fit": round(cost, 2) if np.isfinite(cost) else None}}, None

        # Inverse-map target rows so stretching the surface does not tear narrow components apart.
        scale = 1 + (front - back) / reference.depth
        if scale <= 0:
            return {"status": "unavailable", "score": None, "reason": "Invalid projected bed geometry"}, None
        source_y = np.rint(reference.back + (np.arange(SIZE[1]) - reference.back - back) / scale).astype(int)
        valid = (source_y >= 0) & (source_y < SIZE[1])
        surface = reference.mask[np.clip(source_y, 0, SIZE[1] - 1)] & valid[:, None]
        yy, xx = np.nonzero(surface)
        if len(yy) < 120:
            return {"status": "unavailable", "score": None, "reason": "Insufficient visible bed area"}, None
        rr = source_y[yy]
        actual = frame.tone[yy, xx]
        expected = reference.frame.tone[rr, xx]
        if np.quantile(actual, 0.7) < 22 or np.median(actual) < max(12, np.median(expected) * 0.27):
            return {"status": "unavailable", "score": None, "reason": "The bed is too dark"}, None
        signed = actual - expected
        tone = signed - np.median(signed)
        colors = frame.chroma[yy, xx] - reference.frame.chroma[rr, xx]
        saturation = np.abs(frame.chroma[yy, xx]).max(axis=1)
        neutral = (saturation < 23) & (np.abs(reference.frame.chroma[rr, xx]).max(axis=1) < 23)
        enough_neutral = np.count_nonzero(neutral) >= 60
        bias = np.median(colors[neutral], axis=0) if enough_neutral else 0
        chroma = np.abs(colors - bias).max(axis=1)
        color_noise = float(np.median(chroma[neutral])) if enough_neutral else 5
        pigment = (chroma > max(17, 4 * color_noise)) & (saturation > 23)
        raw_pigment = pigment.copy() if reference.full_bed else None
        _reject_pei_speckles(pigment, chroma, tone, frame.chroma[yy, xx], bias, reference, rr, xx)
        limit = max(18.0, 3.6 * float(np.median(abs(tone))))
        carriage = frame.tone[25:81] - reference.frame.tone[25:81]
        carriage_change = float(np.mean(abs(carriage - np.median(carriage)) > 22))
        foreground = (tone > limit) & (actual > 90)
        if carriage_change < 0.10:
            foreground |= tone < -limit
        foreground &= ~reference.markings[rr, xx]
        mask = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
        mask[yy, xx] = pigment
        pigment_mask = mask.copy()
        colored = _clusters(mask)
        mask[yy, xx] |= foreground
        blobs = _clusters(mask)
        score = sum(size * weight for (size, _), weight in zip(blobs[:2], (1, 0.45))) / len(rr)
        color_present = bool(colored and colored[0][0] >= max(15, len(rr) * 0.0015))
        scale_x, scale_y = size[0] / SIZE[0], size[1] / SIZE[1]
        poly_y = _project(reference.polygon[:, 1], reference, back, front)
        moved = _project(reference.rows, reference, back, front)
        coverage = float(np.mean((moved >= 0) & (moved < SIZE[1])))
        evidence = {"reference": reference.name, "fit": round(cost, 2), "rim_support": round(support, 3),
                    "shift_px": round(front * scale_y),
                    "rear_shift_px": round(back * scale_y), "coverage": round(coverage, 3),
                    "full_bed": reference.full_bed, "threshold": self.threshold,
                    "polygon": [[round(float(x) * scale_x), round(float(y) * scale_y)]
                                for x, y in zip(reference.polygon[:, 0], poly_y)],
                    "regions": [[round(x0 * scale_x), round(y0 * scale_y), round(x1 * scale_x), round(y1 * scale_y)]
                                for _, (x0, y0, x1, y1) in (colored if color_present else blobs)[:4]]}
        if reference.inspection_pose is not None:
            evidence["inspection_pose"] = reference.inspection_pose
        if reference.full_bed:
            evidence["clearance_area"] = "printable footprint"
        evidence["surface_pixels"] = len(rr)
        exposed = np.zeros_like(mask)
        exposed[yy, xx] = ((abs(tone) <= np.clip(2.5 * np.median(abs(tone)), 10, 18))
                           & (chroma <= np.clip(2.5 * color_noise, 9, 16)) & ~mask[yy, xx])
        view = BedView(size, evidence, mask.copy(), pigment_mask, frame.chroma, exposed)
        result = {"status": "unavailable", "score": None, "evidence": evidence}
        settled = cost < 8 and support >= 0.8 and carriage_change < 0.05
        area_threshold = self.threshold / 6 if settled else self.threshold
        evidence.update(area_threshold=round(area_threshold, 5), surface_score=round(score, 5))
        if color_present or score >= area_threshold:
            evidence["signal"] = "pigment" if color_present else "brightness"
            return {**result, "status": "candidate", "score": round(score, 5),
                    "reason": "A connected region differs from the empty bed"}, view
        if (not reference.full_bed or np.min(poly_y) <= 0 or np.max(poly_y) >= SIZE[1] - 1
                or np.min(reference.polygon[:, 0]) <= 0 or np.max(reference.polygon[:, 0]) >= SIZE[0] - 1):
            return {**result, "reason": "Only part of the printable bed is verified visible"}, view
        # A nearby matching grain weakens the positive evidence. It does not
        # certify an entire connected patch as bare at this exact position.
        if not blobs and np.any(raw_pigment != pigment):
            mask[yy, xx] = raw_pigment | foreground
            if _clusters(mask):
                return {**result, "reason": "Unresolved pigment on the inspected surface"}, view
        # A small unclassified change (including on a bed marking) must still veto clearance.
        unexplained_color = chroma > 12
        for sample in reference.empty_chroma:
            # Textured PEI can reproduce different chroma speckles after homing.
            # Only accept a colour actually observed at this pixel on a verified empty plate.
            # Large changes, tone differences and the foreground tests above remain independent.
            other = sample[rr, xx]
            close_to_reference = np.max(abs(other - reference.frame.chroma[rr, xx]), axis=1) <= 32
            matches_sample = np.max(abs(frame.chroma[yy, xx] - other - bias), axis=1) <= 12
            unexplained_color &= ~(close_to_reference & matches_sample)
        if reference.empty_chroma:
            evidence["empty_chroma_samples"] = len(reference.empty_chroma)
        mask[yy, xx] = (abs(tone) > 14) | unexplained_color
        local_change = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(2))
        if (blobs or cost > 12 or support < 0.65 or carriage_change > 0.07 or abs(np.median(signed)) > 22
                or np.max(np.asarray(local_change)) > 115 or np.quantile(abs(tone), 0.97) > 22):
            return {**result, "reason": "The whole bed cannot be confirmed unobstructed"}, view
        evidence["empty_surface"] = True
        return {**result, "reason": "Waiting for a second comparable full-bed view"}, view

    def predict(self, image: Image.Image, printer: dict | None = None, previous_empty: dict | None = None) -> dict:
        return self.inspect(image, printer, previous_empty, photo=printer is None)[0]

    def inspect(self, image: Image.Image, printer: dict | None = None,
                previous_empty: dict | None = None, *, photo: bool = False,
                previous_stationary: BedView | None = None) -> tuple[dict, BedView | None]:
        if abs(image.width / image.height - 16 / 9) > 0.05:
            return {"status": "unavailable", "score": None, "reason": "Unexpected camera aspect ratio"}, None
        frame = _frame(image)
        low, high = np.quantile(frame.tone[78:174, 12:307], (0.10, 0.95))
        if high < 28 or (high < 70 and high - low < 12):
            return {"status": "unavailable", "score": None, "reason": "Insufficient light or visible bed contrast"}, None
        result, view = self._inspect_frame(frame, image, printer or {}, previous_empty)
        if view and "native_inspection" in view.evidence:
            return result, view
        still = photo and printer is None
        parked = (printer and fresh(printer) and idle(printer) and printer.get("light") == 1
                  and not (view and view.evidence.get("empty_surface")))
        if still or parked:
            basis = "single completion photo" if still else "illuminated idle camera"
            supplemental = self._surface_match(frame)
            initial_view = view
            result, view = self._review_chamber(frame, image, result, view, basis,
                                                None if still else previous_stationary, supplemental)
            result, view = self._refine_partial(frame, image, result, view, initial_view, supplemental, basis)
            return self._check_deposits(frame, image, result, view, basis)
        if active_print(printer) and printer.get("light") == 1:
            return self._review_print_surface(frame, image, result, view)
        return result, view

    def _surface_match(self, frame):
        best = None
        for sample in self.photo_surfaces:
            trial = _align(frame, sample)
            if trial[3] >= 0.70 and (best is None or trial[0] < best[0][0]):
                best = trial, sample
        return best

    def _review_print_surface(self, frame, image, result, view):
        supplemental = self._surface_match(frame)
        initial_view = view
        result, view = self._print_surface_evidence(frame, image, result, view, supplemental)
        basis = "illuminated active camera"
        result, view = self._refine_partial(frame, image, result, view, initial_view, supplemental, basis)
        return self._check_deposits(frame, image, result, view, basis)

    def deposit_comparison_view(self, image, reference_name):
        _, measured = self._check_deposits(_frame(image), image, {"status": "unavailable"}, None,
                                            "registered temporal comparison", reference_name)
        return measured

    def _check_deposits(self, frame, image, result, view, basis, reference_name=None):
        if image.width < 640 or image.height < 360:
            return result, view
        evidence = result.get("evidence", {})
        boxes = evidence.get("regions", [])
        check_light = (result["status"] == "candidate" and evidence.get("signal") in
                       ("brightness", "pigment", "localized material", "local print material") and bool(boxes))
        if result["status"] != "unavailable" and not check_light:
            return result, view
        sources = [(r, bare.surface, bare) for r, bare in self.bare_sheets]
        if check_light:
            sources.extend((r, surface, None) for r, surface in self.lighting_surfaces)
        candidates = []
        for reference, surface, bare in sources:
            if reference_name is not None and reference.name != reference_name:
                continue
            fit = _align(frame, reference)
            if fit[0] <= 25 and (fit[3] >= 0.5 or fit[0] <= 17):
                candidates.append((reference, surface, bare, fit))
        if not candidates:
            return result, view
        rgb = _native_image(image)
        detail = _texture_detail(_half(_sensor_levels(rgb)[:, :, 0]))
        registered = []
        for reference, surface, bare, fit in candidates:
            alignment = align_plate(reference, fit, detail)
            if alignment is not None:
                # The moving carriage can hide the rim. In that case require a
                # stronger independent measurement from the sheet itself.
                if fit[3] < 0.5 and (len(alignment.anchors) < 10 or alignment.checks < 3 or alignment.error > 0.7):
                    continue
                registered.append((reference, surface, bare, fit, alignment, alignment.rectify(rgb)))
        if check_light:
            samples = [(r, surface, a, _sensor_levels(rectified).astype(np.float32))
                       for r, surface, _, _, a, rectified in registered]
            remaining, explained = [], []
            foreground = view.foreground if view and evidence.get("signal") in ("brightness", "pigment") else None
            for box in boxes:
                native = [round(v*(360/image.height if i%2 else 640/image.width)) for i, v in enumerate(box)]
                measured = explained_lighting(native, samples, foreground)
                if measured:
                    explained.append({"region": box, **measured})
                else:
                    remaining.append(box)
            if not explained:
                return result, view
            result, view = remove_lighting_regions(result, view, image.size, remaining, explained)
            if remaining:
                return result, view
        for reference, _, bare, fit, alignment, rectified in registered:
            if bare is None:
                continue
            regions, material, pigment = measured_deposits(rectified, reference, bare, alignment)
            if not regions:
                continue
            _, measured = self._compare(_frame(rectified), rectified.size, reference, (fit[0], 0, 0, fit[3]))
            if measured is None:
                continue
            measured = replace(measured, evidence={**measured.evidence, "polygon": bare.polygon},
                               foreground=material, pigment=pigment, exposed=measured.exposed & ~material)
            boxes = [alignment.camera_box(box, image.size) for box in regions]
            camera = alignment.camera_view(measured, frame, image.size, {"basis": basis, "signal": "registered deposit",
                "regions": boxes, "empty_visits": len(reference.inspection_samples), "material_pixels": int(material.sum())})
            camera.evidence.pop("inspection_pose", None)
            camera.evidence.pop("clearance_area", None)
            return {"status": "candidate", "score": round(int(camera.foreground.sum())/camera.evidence["surface_pixels"], 5),
                    "reason": "A localized deposit differs from the measured bare sheet at the same camera coordinates",
                    "evidence": camera.evidence}, camera
        return result, view

    def _print_surface_evidence(self, frame, image, result, view, supplemental):
        reference = next((r for r in self.references if view and r.name == view.evidence["reference"]), None)
        fit = result.get("evidence", {}).get("fit")
        limit = min(11.0, fit if fit is not None else 11.0)
        if supplemental and supplemental[0][0] < limit:
            trial, sample = supplemental
            observed, measured_view = self._compare(frame, image.size, sample, trial)
            if measured_view and (result["status"] != "candidate" or observed["status"] == "candidate"
                                  or explained_regions(image, frame, measured_view, sample, result["evidence"]["regions"])):
                reference, view, result = sample, measured_view, observed
        regions = result.get("evidence", {}).get("regions", [])
        edge = 0.045 * min(image.size)
        peripheral = regions and all(min(x, y, image.width-right, image.height-bottom) < edge
                                     for x, y, right, bottom in regions)
        if view and reference and (result["status"] == "unavailable" or peripheral):
            measured = visible_print_material(image, view, reference, frame)
            if measured is not None:
                return measured
            if result["status"] == "unavailable":
                broad = review_broad_surface(frame, image, self.references+self.photo_surfaces, "illuminated active camera")
                if broad is not None:
                    return broad, None
        elif view is None and result["status"] == "unavailable":
            # At some heights the model covers the plate landmarks. Independent
            # cabinet landmarks can still put a bright or coloured part in the frame.
            observed, _ = self._review_chamber(frame, image, result, None, "illuminated active camera", None, supplemental)
            if observed["status"] == "candidate":
                if observed["evidence"].get("signal") == "matte surface":
                    return observed, None
                sx, sy = SIZE[0] / image.width, SIZE[1] / image.height
                for x, y, right, bottom in observed["evidence"]["regions"]:
                    area = np.s_[round(y*sy):round(bottom*sy), round(x*sx):round(right*sx)]
                    patch = frame.tone[area]
                    visible = (abs(frame.chroma[area]).max(axis=2) > 30) | (patch >= 132)
                    if visible.sum() >= max(40, 0.16 * patch.size):
                        return observed, None
        return result, view

    def _refine_partial(self, frame, image, result, view, initial_view, supplemental, basis):
        evidence = result.get("evidence", {})
        trace = evidence.get("signal") == "filament trace" and not evidence.get("confirmed_by_previous_pigment")
        matte = evidence.get("signal") == "local print material" and bool(evidence.get("matte_boxes"))
        recheck = (result["status"] == "unavailable" and initial_view is not None
                   and initial_view.evidence.get("signal") in ("brightness", "pigment")
                   and not initial_view.evidence.get("full_bed"))
        if ((view is None and not (trace or recheck)) or image.width < 480 or (view and view.evidence.get("full_bed")) or
                result["status"] not in ("candidate", "unavailable")):
            return result, view
        boxes = evidence.get("regions", [])
        check_marking = False
        if result["status"] == "candidate" and not (trace or matte):
            # Independently measured material and substantial interior regions
            # already establish occupancy. Revisit small or peripheral coarse alarms.
            if result["evidence"].get("signal") not in ("brightness", "pigment") or not boxes:
                return result, view
            disputed_sheet = (initial_view is not None and initial_view.evidence["reference"] != view.evidence["reference"]
                              and not initial_view.evidence.get("signal"))
            if supplemental and supplemental[1].name != evidence.get("reference") and supplemental[0][0]+4 < evidence["fit"]:
                disputed_sheet = True
            current = next((r for r in self.references+self.photo_surfaces if r.name == evidence.get("reference")), None)
            # A legend can reflect coloured light. Check those pixels in other
            # measured views even when the legend is well inside the plate.
            marking = current.markings[_reference_rows(view, current, 180)] if current is not None else None
            inner = _interior(view.surface_mask(SIZE), 8)
            substantial = False
            triggered, marked = 0, 0
            for box in boxes:
                x, y, right, bottom = [round(v*SIZE[i % 2]/image.size[i % 2]) for i, v in enumerate(box)]
                area = np.s_[max(0, y):min(180, bottom), max(0, x):min(320, right)]
                support = view.foreground[area]
                count = np.count_nonzero(support)
                substantial |= count >= 48 and np.count_nonzero(inner[area] & support) >= 0.50*count
                triggered += count
                if marking is not None:
                    marked += np.count_nonzero(support & marking[area])
            check_marking = triggered > 0 and marked >= 0.6*triggered
            if substantial and not (disputed_sheet or check_marking):
                return result, view
        options = [supplemental] if supplemental and supplemental[0][0] <= 20 else []
        for existing in (view, initial_view):
            if existing is None:
                continue
            data = existing.evidence
            current = next((r for r in self.references + self.photo_surfaces if r.name == data["reference"]), None)
            if (not current or current.full_bed or current.inspection_pose is not None or data["fit"] > 22
                    or data["rim_support"] < 0.55 or any(r is current for _, r in options)):
                continue
            scale = SIZE[1]/image.height
            options.append(((data["fit"], round(data["rear_shift_px"]*scale),
                             round(data["shift_px"]*scale), data["rim_support"]), current))
        if check_marking:
            for other in self.references:
                if other.inspection_pose is not None or any(other is r for _, r in options):
                    continue
                fit = _align(frame, other)
                if fit[0] <= 24 and fit[3] >= 0.55:
                    options.append((fit, other))
        if not options:
            return result, view
        rgb = _native_image(image)
        detail = _texture_detail(_half(_sensor_levels(rgb)[:, :, 0]))
        for fit, reference in options:
            alignment = align_plate(reference, fit, detail)
            if alignment is None:
                continue
            rectified_image = alignment.rectify(rgb)
            rectified = _frame(rectified_image)
            optical, measured = self._compare(rectified, rectified_image.size, reference, (fit[0], 0, 0, fit[3]))
            if measured is None:
                continue
            if recheck and optical["status"] == "candidate":
                observed = parked_material(frame, reference, alignment, measured, initial_view, image.size, basis, detail)
                if observed is not None:
                    return observed
            patches = pale_regions(rectified_image, reference, measured, alignment)
            if patches:
                material = measured.foreground.copy()
                for _, _, y, x in patches:
                    material[y, x] = True
                measured = replace(measured, foreground=material, exposed=measured.exposed & ~material)
                pale = [alignment.camera_box(p[1], image.size) for p in patches]
                if matte:
                    # Preserve independently measured dark facets for temporal comparisons.
                    # Prefer the directly observed pale outline when it extends beyond the glint.
                    old_boxes = view.evidence["regions"]
                    def overlap(a, b):
                        return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
                    extra = [b for b in pale if any(overlap(a, b) for a in old_boxes)
                             and max(overlap(a, b) for a in old_boxes) < 0.75*(b[2]-b[0])*(b[3]-b[1])]
                    if not extra:
                        continue
                    combined = extra + [a for a in old_boxes if not any(overlap(a, b) for b in extra)]
                    details = {**view.evidence, "regions": combined, "registered_pale_regions": extra}
                    current_material = alignment.on_camera(material) | view.foreground
                    return {**result, "evidence": details}, replace(view, evidence=details, foreground=current_material,
                                                                    exposed=view.exposed & ~current_material)
                camera = alignment.camera_view(measured, frame, image.size, {
                    "basis": basis, "signal": "registered pale material", "regions": pale})
                if result["status"] == "candidate":
                    def separate(old):
                        x, y, right, bottom = old
                        return not any(min(right, b[2]) > max(x, b[0]) and min(bottom, b[3]) > max(y, b[1]) for b in pale)
                    for old in boxes:
                        if not separate(old):
                            continue
                        if trace:
                            native = [round(v * (360/image.height if i % 2 else 640/image.width)) for i, v in enumerate(old)]
                            explained = explains_trace(rectified_image, alignment, reference, [native])
                        else:
                            explained = explains_foreground(alignment, reference, rectified, measured, view, [old])
                        if explained:
                            continue
                        if evidence.get("signal") == "pigment" and plausible_coating_grain(image, old):
                            camera.evidence.setdefault("unconfirmed_regions", []).append(old)
                            continue
                        camera.evidence["regions"].append(old)
                        if view is not None:
                            x, y, right, bottom = [round(v*SIZE[i % 2]/image.size[i % 2]) for i, v in enumerate(old)]
                            area = np.s_[max(0, y):min(180, bottom), max(0, x):min(320, right)]
                            camera.foreground[area] |= view.foreground[area]
                            camera.pigment[area] |= view.pigment[area]
                            camera.exposed[area] &= ~view.foreground[area]
                pixels = sum(p[0] for p in patches)
                return {"status": "candidate", "score": round(pixels/(4*measured.evidence["surface_pixels"]), 5),
                        "reason": "A compact pale feature is locally distinct from the aligned empty plate",
                        "evidence": camera.evidence}, camera
            if result["status"] == "candidate" and not matte and optical["status"] != "candidate":
                if trace:
                    native_boxes = [[round(value * (360/image.height if i % 2 else 640/image.width))
                                     for i, value in enumerate(box)] for box in boxes]
                    explained = explains_trace(rectified_image, alignment, reference, native_boxes)
                else:
                    explained = explains_foreground(alignment, reference, rectified, measured, view, boxes)
                if not explained:
                    continue
                camera = alignment.camera_view(measured, frame, image.size,
                                               {"basis": basis, "regions": [], "explained_regions": boxes})
                camera.evidence.pop("signal", None)
                return {"status": "unavailable", "score": None, "evidence": camera.evidence,
                        "reason": "The apparent foreground is explained by the measured sheet and its front edge"}, camera
        return result, view

    def _review_chamber(self, frame, image, result, view, basis, previous_stationary, supplemental):
        initial_fit = result.get("evidence", {}).get("fit")
        limit = min(16, initial_fit if initial_fit is not None else 16) + 2
        if supplemental is not None and supplemental[0][0] <= limit:
            fit, ref = supplemental
            observed, surface_view = self._compare(frame, image.size, ref, fit)
            if surface_view is not None:
                result, view = observed, surface_view
        reviewed = review_material(frame, image, self.references + self.photo_surfaces, result, view, basis,
                                   previous_stationary)
        evidence = reviewed.get("evidence", {})
        if view and evidence.get("reference") == view.evidence["reference"] and evidence.get("polygon"):
            return reviewed, view
        return reviewed, None

    def _verify_full_view(self, image, view, reference, result, pose, job, previous):
        evidence = view.evidence
        same_pose = (previous and previous.get("reference") == reference.name and previous.get("job") == job
                     and previous.get("pose") and math.dist(previous["pose"], pose) <= 0.5)
        earlier = previous.get("native_inspection", {}) if same_pose else {}
        native = check_native_surface(image, view, reference, earlier)
        evidence.update(pose=pose, job=job)
        evidence["native_inspection"] = native
        if native["status"] == "matched":
            correction = max(abs(v) for v in (*native["alignment_px"], *native["projection_px"]))
            if evidence.get("empty_surface") or correction < 0.2:
                return result
            if result["status"] == "candidate" and not native.get("coarse_regions_match"):
                return result
            # The raw pixels matched the reference, including any earlier
            # foreground boxes. Repeat the ordinary whole-plate criteria after
            # correcting the observed registration error.
            aligned = _frame(aligned_inspection_image(image, reference, native))
            rechecked, _ = self._compare(aligned, image.size, reference, _align(aligned, reference))
            if not rechecked.get("evidence", {}).get("empty_surface"):
                return result
            native.update(coarse_rechecked=True, initial_surface_score=evidence["surface_score"])
            evidence.update(empty_surface=True, surface_score=rechecked["evidence"]["surface_score"], regions=[])
            evidence.pop("signal", None)
            return {**result, "status": "unavailable", "score": None, "reason": "Waiting for a second comparable full-bed view"}
        # A native veto can never become the first half of a later empty pair.
        evidence.pop("empty_surface", None)
        if result["status"] == "candidate" and not native.get("coarse_regions_match"):
            return result
        if "region" in native:
            evidence["regions"] = [native["region"]]
            if native["status"] == "unavailable" and same_pose and native_confirmation(native, earlier):
                native.update(status="candidate", confirmed_in_previous=True,
                              reason="The localized native residual persists in two comparable inspections")
        score = None
        if native["status"] == "candidate":
            evidence["signal"] = "native inspection residual"
            score = round(native["changed_pixels"] / native["compared_pixels"], 5)
        return {**result, "status": native["status"], "score": score, "reason": native["reason"]}

    def _inspect_frame(self, frame: Frame, image: Image.Image, printer: dict,
                       previous_empty: dict | None) -> tuple[dict, BedView | None]:
        size = image.size
        is_fresh = fresh(printer)
        head = printer.get("head") if isinstance(printer.get("head"), dict) else {}
        pose = coordinates(printer)
        axes = printer.get("homed_axes")
        homed_pose = pose if is_fresh and isinstance(axes, str) and all(axis in axes for axis in "xyz") else None
        match, photo_match = self._match(frame, head.get("z") if is_fresh else None, homed_pose)
        result = {"status": "unavailable", "score": None, "reason": "No reference for the current bed height"}
        view = None
        if match is not None:
            _, registration, reference, matches_z = match
            result, view = self._compare(frame, size, reference, registration)
        if result["status"] == "unavailable" and photo_match is not None:
            _, registration, photo_reference, _ = photo_match
            colored, photo_view = self._compare(frame, size, photo_reference, registration)
            if colored["status"] == "candidate" and colored["evidence"].get("signal") == "pigment":
                colored["evidence"]["pose_source"] = "rim and chamber appearance"
                return colored, photo_view
        if match is None:
            return result, view
        evidence = result.get("evidence", {})
        inspection_ready = matches_z and is_fresh and idle(printer) and printer.get("light") == 1 and pose is not None
        if inspection_ready and view and reference.full_bed:
            result = self._verify_full_view(image, view, reference, result, pose,
                                            printer.get("uuid") or printer.get("filename"), previous_empty)
        if not evidence.get("empty_surface"):
            return result, view
        if not inspection_ready:
            return {**result, "reason": "A fresh illuminated idle pose is required to confirm an empty bed"}, view
        evidence.update(empty_view=True, pose=pose, job=printer.get("uuid") or printer.get("filename"))
        if (previous_empty and previous_empty.get("empty_view") and previous_empty["reference"] == reference.name
                and previous_empty["job"] == evidence["job"] and math.dist(previous_empty["pose"], pose) <= 0.5):
            return {**result, "status": "clear", "score": evidence["surface_score"],
                    "reason": "Two comparable unobstructed full-bed views match the empty reference"}, view
        return result, view
