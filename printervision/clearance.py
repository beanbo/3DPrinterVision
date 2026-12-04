"""Check the fine camera detail before an inspection view can count as empty."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageFilter

from .geometry import BedView, _clusters, polygon_mask

if TYPE_CHECKING:
    from .occupancy import Reference


def _inspection_image(image: Image.Image, size: tuple[int, int] | None = None) -> Image.Image:
    frame = image.convert("RGB")
    if size is None:
        frame.thumbnail((640, 360), Image.Resampling.LANCZOS)
    elif frame.size != size:
        frame = frame.resize(size, Image.Resampling.LANCZOS)
    return frame


def _sensor_levels(frame: Image.Image) -> np.ndarray:
    red, green, blue = np.moveaxis(np.asarray(frame.filter(ImageFilter.GaussianBlur(0.7)), np.int16), -1, 0)
    return np.dstack(((red + 2 * green + blue + 2) // 4, red - green, blue - green))


@dataclass(frozen=True)
class InspectionSample:
    rgb: np.ndarray
    levels: np.ndarray


def inspection_sample(image: Image.Image) -> InspectionSample:
    native = _inspection_image(image)
    return InspectionSample(np.asarray(native), _sensor_levels(native))


@dataclass(frozen=True)
class Alignment:
    sample: int
    dx: float
    dy: float
    gain: float
    bias: np.ndarray
    error: float


def _interpolate(sample, y, x):
    """Bilinear sampling for both sparse anchors and a broadcast image grid."""
    height, width = sample.shape[:2]
    y = np.clip(y, 0, height - 1)
    x = np.clip(x, 0, width - 1)
    top, left = np.floor(y).astype(int), np.floor(x).astype(int)
    vertical = np.asarray(y - top, dtype=np.float32)[..., None]
    horizontal = np.asarray(x - left, dtype=np.float32)[..., None]
    bottom, right = np.minimum(top + 1, height - 1), np.minimum(left + 1, width - 1)
    upper = sample[top, left] * (1 - horizontal) + sample[top, right] * horizontal
    lower = sample[bottom, left] * (1 - horizontal) + sample[bottom, right] * horizontal
    return upper * (1 - vertical) + lower * vertical


def _alignment(actual, expected, index, dx, dy, gain):
    difference = actual - np.float32(gain) * expected
    bias = np.median(difference, axis=0)
    residual = abs(difference - bias)
    # A clipped mean breaks ties between two empty visits that differ only in
    # a small patch, while the robust terms determine the overall alignment.
    error = (np.median(residual[:, 0]) + 0.35 * np.quantile(residual[:, 0], 0.85)
             + 0.15 * np.median(residual[:, 1:]) + 0.04 * np.minimum(residual, 20).mean()
             + 0.08 * (abs(dx) + abs(dy)))
    return Alignment(index, dx, dy, gain, bias, float(error))


def _exposed_levels(rgb, gain, bias):
    # Exposure clips each RGB channel before spatial filtering. Reversing those
    # operations creates a false dark fringe at the edge of a bright bed legend.
    green_bias = bias[0] - 0.25 * (bias[1] + bias[2])
    offsets = np.asarray((green_bias + bias[1], green_bias, green_bias + bias[2]), dtype=np.float32)
    exposed = np.rint(np.float32(gain) * rgb + offsets).clip(0, 255).astype(np.uint8)
    return _sensor_levels(Image.fromarray(exposed))


def _align(current, samples, region, row_map) -> Alignment | None:
    # Distributed anchors estimate small mechanical and illumination differences
    # without letting a local piece of filament select its own background.
    height, width = region.shape
    rows, cols = np.nonzero(region[::4, ::4])
    rows, cols = 4 * rows, 4 * cols
    valid = (row_map[rows] >= 4) & (row_map[rows] < height - 4) & (cols >= 4) & (cols < width - 4)
    rows, cols = rows[valid], cols[valid]
    if len(rows) < 60:
        return None
    actual, base_rows = current[rows, cols], row_map[rows]
    integer_rows = np.rint(base_rows).astype(int)
    light_span = np.ptp(np.percentile(actual[:, 0], (10, 90)))
    best = None
    for index, exposure in enumerate(samples):
        sample = exposure.levels
        span = np.ptp(np.percentile(sample[integer_rows, cols, 0], (10, 90)))
        gain = float(np.clip(light_span / span, 0.85, 1.15)) if span > 8 else 1.0
        closest = None
        for dy in (0, -1, 1, -2, 2):
            for dx in (0, -1, 1, -2, 2):
                trial = _alignment(actual, sample[integer_rows + dy, cols + dx], index, dx, dy, gain)
                if closest is None or trial.error < closest.error:
                    closest = trial
        # A fraction of a sensor pixel moves the fine PEI grain and the printed
        # legends. Keep the robust fit on the distributed anchors during refinement.
        center = closest
        for step in (0.5, 0.25, 0.125, 0.0625):
            trials = []
            for dy in (center.dy, center.dy - step, center.dy + step):
                for dx in (center.dx, center.dx - step, center.dx + step):
                    expected = _interpolate(sample, base_rows + dy, cols + dx)
                    trials.append(_alignment(actual, expected, index, dx, dy, gain))
            center = min(trials, key=lambda fit: fit.error)
        if best is None or center.error < best.error:
            best = center
    return best


def aligned_inspection_image(image: Image.Image, reference: Reference, native: dict) -> Image.Image:
    """Put the observation into the measured reference coordinates for a coarse recheck."""
    width, height = native["size"]
    dx, dy = native["alignment_px"]
    rear, front = native["projection_px"]
    base = reference.back * height / reference.mask.shape[0]
    scale = 1 + (front - rear) / (reference.depth * height / reference.mask.shape[0])
    vertical = (base * (1 - scale) + rear - scale * dy) * image.height / height
    matrix = (1, 0, -dx * image.width / width, 0, scale, vertical)
    return image.transform(image.size, Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR)


def _counts_near(mask, ys, xs, radius):
    table = np.pad(mask, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    left, right = np.maximum(0, xs - radius), np.minimum(mask.shape[1], xs + radius + 1)
    top, bottom = np.maximum(0, ys - radius), np.minimum(mask.shape[0], ys + radius + 1)
    return table[bottom, right] - table[top, right] - table[bottom, left] + table[top, left]


def _fragmented_change(signed, region):
    # A segmented strand can leave several short arcs, each too small to form
    # a solid component. Look for nearby pixels changing in the same channel
    # and direction, with support over more than a single grain of the coating.
    best = None
    for channel in range(3):
        for sign in (-1, 1):
            change = signed[:, :, channel] * sign
            seeds = region & (change >= 1.55)
            ys, xs = np.nonzero(seeds)
            if len(xs) < 9:
                continue
            counts = _counts_near(seeds, ys, xs, 15)
            peak = int(counts.argmax())
            coherent = int(counts[peak])
            if coherent < 9 or (best and coherent <= best[0]):
                continue
            x, y = xs[peak], ys[peak]
            close = (abs(xs - x) <= 15) & (abs(ys - y) <= 15)
            left, right = int(xs[close].min()), int(xs[close].max()) + 1
            top, bottom = int(ys[close].min()), int(ys[close].max()) + 1
            if max(right - left, bottom - top) < 7:
                continue
            patch = np.s_[max(0, top - 2):bottom + 2, max(0, left - 2):right + 2]
            support = int(np.count_nonzero(region[patch] & (change[patch] >= 0.9)))
            if support >= max(14, 1.4 * coherent):
                best = coherent, support, (left, top, right, bottom), channel, sign
    return best


def _above_nearby_rate(seeds, region, x, y):
    # PEI grain and sensor noise are stronger in some horizontal bands. Compare
    # a group with the surrounding visible sheet before it vetoes a single view.
    inner = np.s_[max(0, y - 15):y + 16, max(0, x - 15):x + 16]
    outer = np.s_[max(0, y - 29):y + 30, max(0, x - 51):x + 52]
    pixels = int(region[inner].sum())
    surrounding = int(region[outer].sum()) - pixels
    if surrounding < pixels:
        return True
    hits = int(seeds[inner].sum())
    expected = (int(seeds[outer].sum()) - hits) * pixels / surrounding
    return bool(hits - expected >= 6 * np.sqrt(max(1, expected)))


def _weak_samples(signed, region):
    """Keep compact, spatially separated groups for comparison with the next observed frame."""
    groups = []
    width = region.shape[1]
    for channel in range(3):
        for sign in (-1, 1):
            change = signed[:, :, channel] * sign
            seeds = region & (change >= 1.15)
            ys, xs = np.nonzero(seeds)
            if len(xs) < 8:
                continue
            counts = _counts_near(seeds, ys, xs, 15)
            for _ in range(3):
                peak = int(counts.argmax())
                if counts[peak] < 8:
                    break
                nearby = (abs(xs - xs[peak]) <= 15) & (abs(ys - ys[peak]) <= 15)
                counts[nearby] = 0
                y, x = ys[nearby], xs[nearby]
                if max(np.ptp(x), np.ptp(y)) < 7 or len(np.unique((y // 4) * width + x // 4)) < 3:
                    continue
                strongest = np.argsort(change[y, x], kind="stable")[-32:]
                groups.append({"direction": [channel, sign], "pixels": (y[strongest] * width + x[strongest]).tolist(),
                               "above_nearby_rate": _above_nearby_rate(seeds, region, int(np.median(x)), int(np.median(y)))})
    return sorted(groups, key=lambda group: len(group["pixels"]), reverse=True)[:5]


def _persistent_samples(groups, previous, width):
    for current in groups:
        for old in previous.get("weak_samples", []):
            if current["direction"] != old["direction"]:
                continue
            shared = sorted(set(current["pixels"]).intersection(old["pixels"]))
            if len(shared) < 7:
                continue
            y, x = np.divmod(shared, width)
            if max(np.ptp(x), np.ptp(y)) >= 6 and len(np.unique((y // 4) * width + x // 4)) >= 3:
                return shared, current["direction"]
    return None


def native_confirmation(current: dict, previous: dict) -> bool:
    if (current.get("weak_only") or previous.get("weak_only")
            or previous.get("status") not in ("candidate", "unavailable") or "region" not in previous
            or previous.get("source_size") != current["source_size"] or previous.get("sample") != current["sample"]
            or previous.get("direction") != current["direction"]):
        return False
    x0, y0, x1, y1 = current["region"]
    left, top, right, bottom = previous["region"]
    overlap = max(0, min(right, x1) - max(left, x0)) * max(0, min(bottom, y1) - max(top, y0))
    return overlap >= 0.45 * min((x1 - x0) * (y1 - y0), (right - left) * (bottom - top))


def check_native_surface(image: Image.Image, view: BedView, reference: Reference, previous: dict | None = None) -> dict:
    """Return a localized finding, an abstention, or a match with the measured bare surface."""
    samples = reference.inspection_samples
    height, width = samples[0].levels.shape[:2]
    size = width, height
    if image.width < width or image.height < height:
        return {"status": "unavailable", "reason": "The inspection image has less detail than its calibrated capture"}
    region = view.surface_mask(size)
    scale_y = height / view.size[1]
    front, rear = (view.evidence[k] * scale_y for k in ("shift_px", "rear_shift_px"))
    base = reference.back * height / reference.mask.shape[0]
    scale = 1 + (front - rear) / (reference.depth * height / reference.mask.shape[0])
    if scale <= 0:
        return {"status": "unavailable", "reason": "The native inspection geometry is invalid"}
    original_rows = np.arange(height)
    row_map = base + (original_rows - base - rear) / scale
    current = _sensor_levels(_inspection_image(image, size))
    fit = _align(current, samples, region, row_map)
    # A bright part next to the front legend can bias the coarse rim position.
    # The measured inspection pose also supplies an unwarped hypothesis.
    if not np.array_equal(row_map, original_rows):
        fixed = _align(current, samples, region, original_rows)
        if fixed is not None and (fit is None or fixed.error < fit.error):
            fit, row_map = fixed, original_rows
            rear = front = 0.0
    if fit is None or fit.error > 16:
        return {"status": "unavailable", "reason": "The native plate texture could not be matched reliably"}
    rows, cols = row_map + fit.dy, np.arange(width) + fit.dx
    valid = ((rows >= 0) & (rows < height))[:, None] & ((cols >= 0) & (cols < width))
    source_region = polygon_mask(reference.polygon, reference.mask.shape[::-1], size)
    source_y, source_x = np.nonzero(source_region)
    if (np.any(region & ~valid) or source_x.min() < cols[0] or source_x.max() > cols[-1]
            or source_y.min() < rows[0] or source_y.max() > rows[-1]):
        return {"status": "unavailable", "reason": "The full native inspection area could not be compared"}
    mapped = np.ix_(np.rint(rows).astype(int).clip(0, height - 1), np.rint(cols).astype(int).clip(0, width - 1))
    region = region | (valid & source_region[mapped])
    expected = _interpolate(samples[fit.sample].rgb, rows[:, None], cols[None, :])
    delta = current - _exposed_levels(expected, fit.gain, fit.bias)
    noise = np.quantile(abs(delta[::4, ::4][region[::4, ::4]]), 0.8, axis=0)
    limits = np.maximum([5.0, 8.0, 8.0], noise * [2.65, 5.0, 5.0])
    signed = delta / limits
    strength = np.max(abs(signed), axis=2)
    changed = region & (strength >= 1)
    evidence = {"size": list(size), "source_size": list(image.size), "compared_pixels": int(region.sum()), "sample": fit.sample,
                "alignment_px": [fit.dx, fit.dy], "projection_px": [rear, front], "gain": round(fit.gain, 4),
                "fit": round(fit.error, 2)}
    if view.evidence.get("signal") and view.evidence.get("regions"):
        explained = True
        for box in view.evidence["regions"]:
            left, top, right, bottom = [
                round(v * (width / image.width if i % 2 == 0 else height / image.height))
                for i, v in enumerate(box)]
            area = np.s_[top:bottom, left:right]
            patch = signed[area][region[area]]
            if (not len(patch) or abs(np.median(patch, axis=0)).max() >= 0.35
                    or np.quantile(abs(patch).max(axis=1), 0.8) >= 0.95):
                explained = False
                break
        evidence["coarse_regions_match"] = explained
    if changed.sum() > 0.09 * region.sum():
        return {**evidence, "status": "unavailable", "reason": "Too much of the native inspection surface changed"}

    def source_box(bounds):
        left, top, right, bottom = bounds
        return [round(left * image.width / width), round(top * image.height / height),
                round(right * image.width / width), round(bottom * image.height / height)]

    uncertain = None
    quiet = noise.max() < 1.6
    for count, (left, top, right, bottom) in _clusters(changed, opening=False, minimum=6 if quiet else 12):
        p = strength[top:bottom, left:right]
        strong = int(np.count_nonzero(region[top:bottom, left:right] & (p >= 1.8)))
        if strong < (2 if quiet else 4):
            continue
        area = np.s_[top:bottom, left:right]
        signal = signed[area][region[area] & (p >= 1.8)].mean(axis=0)
        axis = int(abs(signal).argmax())
        local = {**evidence, "region": source_box((left, top, right, bottom)), "changed_pixels": count,
                 "strong_pixels": strong, "direction": [axis, int(np.sign(signal[axis]))]}
        if count >= (10 if quiet else 16) and strong >= max(5 if quiet else 8, 0.12 * count):
            return {**local, "status": "candidate", "reason": "A localized residual is visible in the native inspection frame"}
        if uncertain is None:
            uncertain = {**local, "status": "unavailable", "reason": "A small change on the inspected plate remains unresolved"}
    group = _fragmented_change(signed, region)
    if group:
        coherent, support, bounds, channel, sign = group
        local = {**evidence, "region": source_box(bounds), "coherent_pixels": coherent, "changed_pixels": support,
                 "direction": [channel, sign]}
        if coherent >= 14:
            return {**local, "status": "candidate", "reason": "Several nearby filament fragments differ from the bare plate"}
        uncertain = {**local, "status": "unavailable", "reason": "A fragmented change needs a second comparable inspection"}
    weak = _weak_samples(signed, region)
    if weak:
        evidence["weak_samples"] = weak
        if uncertain:
            uncertain["weak_samples"] = weak
        if previous and previous.get("sample") == fit.sample and previous.get("source_size") == list(image.size):
            repeated = _persistent_samples(weak, previous, width)
            if repeated:
                pixels, direction = repeated
                y, x = np.divmod(pixels, width)
                box = source_box((x.min(), y.min(), x.max() + 1, y.max() + 1))
                return {**evidence, "status": "candidate", "region": box, "direction": direction,
                        "changed_pixels": len(pixels), "confirmed_in_previous": True,
                        "reason": "The same separated pixels changed in two independent inspection frames"}
        first = next((g for g in weak if len(g["pixels"]) >= 12 and g["above_nearby_rate"]), None)
        if not uncertain and first:
            y, x = np.divmod(first["pixels"], width)
            return {**evidence, "status": "unavailable", "region": source_box((x.min(), y.min(), x.max() + 1, y.max() + 1)),
                    "direction": first["direction"], "changed_pixels": len(x), "weak_only": True,
                    "reason": "Weak localized differences need a second comparable inspection"}
    return uncertain or {**evidence, "status": "matched"}
