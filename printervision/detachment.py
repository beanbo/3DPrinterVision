"""Conservative two-frame detector for a part disappearing or moving on a CC2 bed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .geometry import BedView
from .telemetry import coordinates, fresh, same_print


SIZE = (320, 180)
MIN_REGION_PIXELS = 45


@dataclass(frozen=True)
class Region:
    count: int
    box: tuple[int, int, int, int]
    center: tuple[float, float]
    color: np.ndarray
    contrast: float


def _result(status: str, reason: str, score: float | None = None, **evidence) -> dict:
    result = {"status": status, "score": score, "reason": reason}
    if evidence:
        result["evidence"] = evidence
    return result


def active_print(printer: dict | None) -> bool:
    if not fresh(printer) or printer.get("status") != 2:
        return False
    state = printer.get("native_state") or printer.get("state")
    layer = printer.get("current_layer")
    return state == "printing" and type(layer) is int and layer >= 1 and bool(printer.get("filename"))


def pose_distance(head: tuple, old_head: tuple, registered: bool = False) -> float | None:
    xy = math.dist(head[:2], old_head[:2])
    dz = abs(head[2] - old_head[2])
    if (dz > 2.4 or min(head[2], old_head[2]) < -1 or max(head[2], old_head[2]) > (256 if registered else 42)
            or (not registered and xy > 40)):
        return None
    return xy + 6 * dz


def _frame(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(SIZE, Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(0.8))
    color = np.asarray(image, dtype=np.float32)
    r, g, b = np.moveaxis(color, -1, 0)
    tone = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack((tone, 0.65 * (r - g), 0.65 * (b - g)), axis=-1)


def _bed_mask(z: float) -> np.ndarray:
    """Interior only: crop bed markings, the front edge and the far carriage area."""
    mask = Image.new("L", SIZE)
    shift = min(14, max(0, round(z * 0.35)))
    ImageDraw.Draw(mask).polygon([(28, 108 + shift), (290, 100 + shift), (286, 110 + shift),
                                  (171, 164 + shift), (35, 164 + shift)], fill=1)
    return np.asarray(mask, dtype=bool)


def _align(old: np.ndarray, new: np.ndarray, bed: np.ndarray) -> tuple[np.ndarray, tuple[int, int], float]:
    """Align on perimeter pixels where the effect of a moving part is limited."""
    rows, cols = np.nonzero(bed)
    inner = np.asarray(Image.fromarray(bed.astype(np.uint8)).filter(ImageFilter.MinFilter(9)))
    perimeter = (inner[rows, cols] == 0) & (rows % 2 == 0) & (cols % 2 == 0)
    rows, cols = rows[perimeter], cols[perimeter]
    if len(rows) < 35:
        return old, (0, 0), float("inf")
    actual = new[rows, cols, 0]
    best = (float("inf"), 0, 0)
    for dy in range(-5, 6):
        for dx in range(-2, 3):
            valid = ((rows - dy < SIZE[1]) & (rows - dy >= 0) & (cols - dx >= 0) & (cols - dx < SIZE[0]))
            if np.count_nonzero(valid) < 35:
                continue
            diff = actual[valid] - old[rows[valid] - dy, cols[valid] - dx, 0]
            residual = np.abs(diff - np.median(diff))
            cost = float(np.median(residual) + 0.35 * np.quantile(residual, 0.76) + 0.24 * (abs(dy) + abs(dx)))
            if cost < best[0]:
                best = cost, dy, dx
    cost, dy, dx = best
    moved = np.roll(old, (dy, dx), axis=(0, 1))
    if dy < 0:
        bed[dy:] = False
    elif dy > 0:
        bed[:dy] = False
    if dx < 0:
        bed[:, dx:] = False
    elif dx > 0:
        bed[:, :dx] = False
    return moved, (dx, dy), cost


def _components(mask: np.ndarray) -> list[np.ndarray]:
    binary = Image.fromarray(mask.astype(np.uint8) * 255)
    binary = binary.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    grid = np.asarray(binary).copy()
    width, height = SIZE
    components = []
    for sy, sx in zip(*np.nonzero(grid)):
        if not grid[sy, sx]:
            continue
        start = (int(sy), int(sx))
        queue = [start]
        points = []
        grid[start] = 0
        while queue:
            y, x = queue.pop()
            points.append((y, x))
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < height and 0 <= xx < width and grid[yy, xx]:
                    grid[yy, xx] = 0
                    queue.append((yy, xx))
        if len(points) >= MIN_REGION_PIXELS:
            components.append(np.asarray(points))
    return components


def _regions(old: np.ndarray, new: np.ndarray, bed: np.ndarray, changed: np.ndarray,
             material: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[list[Region], list[Region]]:
    lost, gained = [], []
    for points in _components(changed):
        rows, cols = points.T
        y0, y1 = int(rows.min()), int(rows.max()) + 1
        x0, x1 = int(cols.min()), int(cols.max()) + 1
        ys = slice(max(0, y0 - 6), min(SIZE[1], y1 + 6))
        xs = slice(max(0, x0 - 6), min(SIZE[0], x1 + 6))
        ring = bed[ys, xs] & ~changed[ys, xs]
        if ring.sum() < 35:
            continue
        old_color = np.median(old[rows, cols], axis=0)
        new_color = np.median(new[rows, cols], axis=0)
        old_contrast = float(np.linalg.norm(old_color - np.median(old[ys, xs][ring], axis=0)))
        new_contrast = float(np.linalg.norm(new_color - np.median(new[ys, xs][ring], axis=0)))
        box = x0, y0, x1, y1
        center = float(cols.mean()), float(rows.mean())
        support_delta = (float(np.mean(material[0][rows, cols]) - np.mean(material[1][rows, cols]))
                         if material is not None else 0.0)
        if (old_contrast >= 23 and new_contrast <= min(12, old_contrast * 0.44)
                and (material is None or support_delta >= 0.25)):
            lost.append(Region(len(points), box, center, old_color, old_contrast))
        if (new_contrast >= 23 and old_contrast <= min(12, new_contrast * 0.44)
                and (material is None or support_delta <= -0.25)):
            gained.append(Region(len(points), box, center, new_color, new_contrast))
    return lost, gained


def _exposed_footprints(previous_material, exposed_now, changed, bed):
    """Find a substantial prior component whose pixels now match the measured bare plate."""
    for points in sorted(_components(previous_material & bed), key=len, reverse=True):
        y, x = points.T
        returned = int(np.count_nonzero(exposed_now[y, x] & changed[y, x]))
        if returned >= MIN_REGION_PIXELS and returned >= 0.7 * len(points):
            yield (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1), returned, len(points)


def detect_detachment(image: Image.Image, previous: Image.Image | None, printer: dict | None,
                      previous_printer: dict | None, bed_views: tuple[BedView | None, BedView | None] | None = None) -> dict:
    """Require a stable view and look for loss of an existing foreground silhouette."""
    if not active_print(printer) or not active_print(previous_printer) or previous is None:
        return _result("unavailable", "Two frames from an active print with fresh telemetry are required")
    if not same_print(printer, previous_printer):
        return _result("unavailable", "The frames do not belong to the same print")
    if (printer.get("light") is not None and previous_printer.get("light") is not None
            and printer["light"] != previous_printer["light"]):
        return _result("unavailable", "The chamber light changed between frames")
    head, old_head = coordinates(printer), coordinates(previous_printer)
    if head is None or old_head is None:
        return _result("unavailable", "Toolhead position is unavailable")
    return compare_poses(image, previous, head, old_head, bed_views)


def compare_poses(image: Image.Image, previous: Image.Image, head: tuple, old_head: tuple,
                  bed_views: tuple[BedView | None, BedView | None] | None = None) -> dict:
    """Compare visible motion; operational callers additionally require a continuous active job."""
    if image.size != previous.size or not image.height or abs(image.width / image.height - 16 / 9) > 0.04:
        return _result("unavailable", "The CC2 camera framing changed")
    xy = math.dist(head[:2], old_head[:2])
    dz = abs(head[2] - old_head[2])
    if pose_distance(head, old_head, registered=bed_views is not None) is None:
        return _result("unavailable", "Toolhead or bed position changed too much", xy_mm=round(xy, 2), z_mm=round(dz, 2))

    if bed_views is None:
        bed = _bed_mask(head[2])
    else:
        current_view, old_view = bed_views
        if current_view is None or old_view is None:
            return _result("unavailable", "Both frames need a registered bed view")
        current_bed, old_bed = current_view.surface_mask(SIZE), old_view.surface_mask(SIZE)
        bed = current_bed & old_bed
        if np.count_nonzero(bed) < max(400, 0.75 * np.count_nonzero(old_bed | current_bed)):
            return _result("unavailable", "The registered bed views have insufficient overlap")
    old, new = _frame(previous), _frame(image)
    if min(np.quantile(old[:, :, 0][bed], 0.85), np.quantile(new[:, :, 0][bed], 0.85)) < 25:
        return _result("unavailable", "The bed is too dark for a temporal comparison")
    band = new[32:105, :, 0] - old[32:105, :, 0]
    head_area = np.ones_like(band, dtype=bool)
    if bed_views is not None:
        head_area &= ~(old_bed | current_bed)[32:105, :]
    upper = band[8:67, 12:307][head_area[8:67, 12:307]]
    if upper.size < 60:
        return _result("unavailable", "The carriage view cannot be compared")
    band = abs(band - np.median(upper))
    optical_change = float(np.mean(band[8:67, 12:307][head_area[8:67, 12:307]] > 24))
    if optical_change > 0.29:
        return _result("unavailable", "The optical toolhead view changed")
    if xy > 40 and optical_change > 0.10:
        return _result("unavailable", "Different head poses lack optical agreement", xy_mm=round(xy, 2))

    aligned, shift, cost = _align(old, new, bed)
    if cost > 14:
        return _result("unavailable", "The bed could not be aligned",
                       alignment_error=round(cost, 2) if math.isfinite(cost) else None)
    material = None
    geometry = {}
    background = bed
    has_shared_background = False
    if bed_views is not None:
        dx, dy = shift
        bed &= np.roll(old_bed, (dy, dx), axis=(0, 1))
        old_material = np.roll(old_view.material_mask(SIZE), (dy, dx), axis=(0, 1))
        visible_material = np.count_nonzero(old_material & bed)
        total_material = np.count_nonzero(old_material)
        if visible_material < MIN_REGION_PIXELS or visible_material < 0.8 * total_material:
            return _result("unavailable", "Too little of the earlier foreground is comparable")
        material = old_material, current_view.material_mask(SIZE)
        old_exposed = np.roll(old_view.exposed, (dy, dx), axis=(0, 1))
        shared_background = bed & old_exposed & current_view.exposed
        has_shared_background = shared_background.sum() >= max(100, 0.15 * bed.sum())
        if has_shared_background:
            background = shared_background
        geometry = {"view_source": "registered plate", "compared_pixels": int(bed.sum()),
                    "earlier_foreground_coverage": round(float(visible_material) / total_material, 3)}
    difference = new - aligned
    offset = np.median(difference[background], axis=0)
    if abs(offset[0]) > 30:
        return _result("unavailable", "Lighting changed too much")
    residual = np.linalg.norm(difference - offset, axis=-1)
    noise = float(np.median(residual[background]))
    changed = bed & (residual > max(19, 3.6 * noise))
    widespread = changed.sum() > 0.24 * bed.sum()
    if widespread:
        # A large part can genuinely leave a large area empty. Require an
        # independent stationary background and a material-to-bed explanation.
        if not has_shared_background:
            return _result("unavailable", "Too much of the bed changed between frames")
        explained = (old_material & current_view.exposed) | (old_exposed & material[1])
        if np.count_nonzero(changed & explained) <= 0.5 * changed.sum():
            return _result("unavailable", "The widespread change does not match exposed plate")
    lost, gained = _regions(aligned, new, bed, changed, material)

    def pixels(box: tuple) -> list[int]:
        return [round(v * (image.width / SIZE[0] if i % 2 == 0 else image.height / SIZE[1]))
                 for i, v in enumerate(box)]

    def carriage_crossed(box: tuple) -> bool:
        # A local head pass can move its shadow while most of the upper frame stays still.
        left, _, right, _ = box
        x0, x1 = max(0, left - 12), min(SIZE[0], right + 12)
        local = band[:, x0:x1][head_area[:, x0:x1]]
        return local.size < 35 or float(np.mean(local > 18)) > 0.12

    uncertain = None
    for source in sorted(lost, key=lambda region: region.count, reverse=True):
        for destination in gained:
            distance = math.dist(source.center, destination.center)
            ratio = destination.count / source.count
            color_error = float(np.linalg.norm(source.color + offset - destination.color))
            if 7 <= distance <= 105 and 0.4 <= ratio <= 2.5 and color_error <= 28:
                if carriage_crossed(source.box) or carriage_crossed(destination.box):
                    uncertain = _result("unavailable", "Carriage motion crosses the apparent displacement",
                                        from_box=pixels(source.box))
                    continue
                score = min(0.99, 0.66 + source.count / 1100 + (28 - color_error) / 185)
                return _result("candidate", "Similar foreground disappeared and reappeared elsewhere", round(score, 3),
                               from_box=pixels(source.box), to_box=pixels(destination.box), alignment=list(shift), **geometry)
    if has_shared_background:
        for box, returned, original in _exposed_footprints(old_material, current_view.exposed, changed, bed):
            if carriage_crossed(box) or (xy > 20 and optical_change > 0.07):
                uncertain = _result("unavailable", "Carriage motion obscures the earlier material", from_box=pixels(box))
                continue
            return _result("candidate", "The calibrated bare plate is visible where material was present",
                           round(returned / original, 3), from_box=pixels(box), returned_pixels=returned,
                           previous_pixels=original, alignment=list(shift), **geometry)
    if lost:
        source = max(lost, key=lambda region: region.count)
        x0, y0, x1, y1 = source.box
        if source.count >= 90 and source.contrast >= 32 and min(x1 - x0, y1 - y0) >= 7:
            if (xy > 20 and (bed_views is None or optical_change > 0.07)) or optical_change > 0.18 or carriage_crossed(source.box):
                return _result("unavailable", "A single disappearing region needs a more stable toolhead view",
                               from_box=pixels(source.box), alignment=list(shift))
            score = min(0.86, 0.56 + source.count / 1600 + (source.contrast - 32) / 230)
            return _result("candidate", "A foreground region disappeared from its previous position", round(score, 3),
                           from_box=pixels(source.box), alignment=list(shift), **geometry)
    if uncertain is not None:
        return uncertain
    if widespread:
        return _result("unavailable", "Widespread change without a localized disappearance")
    return _result("clear", "No stable foreground disappearance was detected", 0.0, alignment=list(shift), **geometry)
