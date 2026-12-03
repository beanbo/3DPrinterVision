"""Conservative two-frame detector for a part disappearing or moving on a CC2 bed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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


def pose_distance(head: tuple, old_head: tuple) -> float | None:
    xy = math.dist(head[:2], old_head[:2])
    dz = abs(head[2] - old_head[2])
    if xy > 40 or dz > 2.4 or max(head[2], old_head[2]) > 42:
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
    perimeter = ((cols < 48) | (cols > 230) | (rows > 147)) & (rows % 2 == 0) & (cols % 2 == 0)
    rows, cols = rows[perimeter], cols[perimeter]
    actual = new[rows, cols, 0]
    best = (float("inf"), 0, 0)
    for dy in range(-5, 6):
        valid = (rows - dy < SIZE[1]) & (rows - dy >= 0)
        for dx in range(-2, 3):
            diff = actual[valid] - old[rows[valid] - dy, cols[valid] - dx, 0]
            residual = np.abs(diff - np.median(diff))
            cost = float(np.median(residual) + 0.35 * np.quantile(residual, 0.76) + 0.24 * (abs(dy) + abs(dx)))
            if cost < best[0]:
                best = cost, dy, dx
    cost, dy, dx = best
    moved = np.roll(old, (dy, dx), axis=(0, 1))
    if dy < 0:
        bed[dy:] = False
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


def _regions(old: np.ndarray, new: np.ndarray, bed: np.ndarray, changed: np.ndarray) -> tuple[list[Region], list[Region]]:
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
        if old_contrast >= 23 and new_contrast <= min(12, old_contrast * 0.44):
            lost.append(Region(len(points), box, center, old_color, old_contrast))
        if new_contrast >= 23 and old_contrast <= min(12, new_contrast * 0.44):
            gained.append(Region(len(points), box, center, new_color, new_contrast))
    return lost, gained


def detect_detachment(image: Image.Image, previous: Image.Image | None, printer: dict | None,
                      previous_printer: dict | None) -> dict:
    """Require a stable view and look for loss of an existing foreground silhouette."""
    if not active_print(printer) or not active_print(previous_printer) or previous is None:
        return _result("unavailable", "Two frames from an active print with fresh telemetry are required")
    if not same_print(printer, previous_printer):
        return _result("unavailable", "The frames do not belong to the same print")
    if image.size != previous.size or not image.height or abs(image.width / image.height - 16 / 9) > 0.04:
        return _result("unavailable", "The CC2 camera framing changed")
    head, old_head = coordinates(printer), coordinates(previous_printer)
    if head is None or old_head is None:
        return _result("unavailable", "Toolhead position is unavailable")
    xy = math.dist(head[:2], old_head[:2])
    dz = abs(head[2] - old_head[2])
    if pose_distance(head, old_head) is None:
        return _result("unavailable", "Toolhead or bed position changed too much", xy_mm=round(xy, 2), z_mm=round(dz, 2))

    old, new = _frame(previous), _frame(image)
    bed = _bed_mask(head[2])
    if min(np.quantile(old[:, :, 0][bed], 0.85), np.quantile(new[:, :, 0][bed], 0.85)) < 25:
        return _result("unavailable", "The bed is too dark for a temporal comparison")
    upper = new[40:99, 12:307, 0] - old[40:99, 12:307, 0]
    optical_change = float(np.mean(np.abs(upper - np.median(upper)) > 24))
    if optical_change > 0.29:
        return _result("unavailable", "The optical toolhead view changed")

    aligned, shift, cost = _align(old, new, bed)
    if cost > 14:
        return _result("unavailable", "The bed could not be aligned", alignment_error=round(cost, 2))
    difference = new - aligned
    offset = np.median(difference[bed], axis=0)
    if abs(offset[0]) > 30:
        return _result("unavailable", "Lighting changed too much")
    residual = np.linalg.norm(difference - offset, axis=-1)
    noise = float(np.median(residual[bed]))
    changed = bed & (residual > max(19, 3.6 * noise))
    if changed.sum() > 0.24 * bed.sum():
        return _result("unavailable", "Too much of the bed changed between frames")
    lost, gained = _regions(aligned, new, bed, changed)

    def pixels(region: Region) -> list[int]:
        return [round(v * (image.width / SIZE[0] if i % 2 == 0 else image.height / SIZE[1]))
                for i, v in enumerate(region.box)]

    def carriage_crossed(region: Region) -> bool:
        # A local head pass can move its shadow while most of the upper frame stays still.
        left, _, right, _ = region.box
        x0, x1 = max(0, left - 12), min(SIZE[0], right + 12)
        band = new[32:105, x0:x1, 0] - old[32:105, x0:x1, 0]
        return float(np.mean(abs(band - np.median(upper)) > 18)) > 0.12

    for source in sorted(lost, key=lambda region: region.count, reverse=True):
        for destination in gained:
            distance = math.dist(source.center, destination.center)
            ratio = destination.count / source.count
            color_error = float(np.linalg.norm(source.color + offset - destination.color))
            if 7 <= distance <= 105 and 0.4 <= ratio <= 2.5 and color_error <= 28:
                if carriage_crossed(source) or carriage_crossed(destination):
                    return _result("unavailable", "Carriage motion crosses the apparent displacement", from_box=pixels(source))
                score = min(0.99, 0.66 + source.count / 1100 + (28 - color_error) / 185)
                return _result("candidate", "Similar foreground disappeared and reappeared elsewhere", round(score, 3),
                               from_box=pixels(source), to_box=pixels(destination), alignment=list(shift))
    if lost:
        source = max(lost, key=lambda region: region.count)
        x0, y0, x1, y1 = source.box
        if source.count >= 90 and source.contrast >= 32 and min(x1 - x0, y1 - y0) >= 7:
            if xy > 20 or optical_change > 0.18 or carriage_crossed(source):
                return _result("unavailable", "A single disappearing region needs a more stable toolhead view",
                               from_box=pixels(source), alignment=list(shift))
            score = min(0.86, 0.56 + source.count / 1600 + (source.contrast - 32) / 230)
            return _result("candidate", "A foreground region disappeared from its previous position", round(score, 3),
                           from_box=pixels(source), alignment=list(shift))
    return _result("clear", "No stable foreground disappearance was detected", 0.0, alignment=list(shift))
