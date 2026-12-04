"""Verify small deposits against the native detail of independent bare-sheet visits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from .clearance import _interpolate, _sensor_levels
from .geometry import _clusters, polygon_mask
from .matte_surface import half_resolution
from .photo import _interior
from .plate_alignment import fit_patch, patch_prediction
from .print_material import _texture_detail


def _channels(levels):
    return np.dstack((levels, levels[:, :, 1]-levels[:, :, 2]))


def _maximum(values):
    # Allow two sensor pixels of uncertainty at colour fringes and printed legends.
    h, w = values.shape[:2]
    padded = np.pad(values, ((2, 2), (0, 0), (0, 0)), mode="edge")
    vertical = np.maximum.reduce([padded[i:i+h] for i in range(5)])
    padded = np.pad(vertical, ((0, 0), (2, 2), (0, 0)), mode="edge")
    return np.maximum.reduce([padded[:, i:i+w] for i in range(5)])


@dataclass(frozen=True)
class BareSheet:
    surface: np.ndarray
    low: np.ndarray
    high: np.ndarray
    texture: tuple
    polygon: list

    @classmethod
    def from_reference(cls, reference, material_polygon=None):
        samples = reference.inspection_samples
        if len(samples) < 2 or any(s.levels.shape != (360, 640, 3) for s in samples):
            return None
        values = [_channels(s.levels) for s in samples]
        if material_polygon is None:
            polygon = (2*reference.polygon).tolist()
            measured = reference.mask.repeat(2, 0).repeat(2, 1)
        else:
            vertices = np.asarray(material_polygon, dtype=float)
            if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3 or not np.isfinite(vertices).all()
                    or np.any(vertices < 0) or np.any(vertices > (640, 360))):
                raise ValueError("Invalid visible material polygon")
            polygon = vertices.tolist()
            measured = polygon_mask(polygon, (640, 360), (640, 360))
        surface = _interior(measured, 3)
        if surface.sum() < 150 or not surface[::6, ::6].any():
            raise ValueError("The material polygon has insufficient visible surface")
        return cls(surface, -_maximum(-np.minimum.reduce(values)), _maximum(np.maximum.reduce(values)),
                   tuple(_texture_detail(s.levels[:, :, 0].astype(np.float32)) for s in samples), polygon)


def _proposals(current, reference, sheet):
    values = _channels(current)
    sampled = sheet.surface[::6, ::6]
    bias = np.median((values[::6, ::6] - _channels(reference.native_levels[::6, ::6]))[sampled], axis=0)
    values = values - bias.clip((-30, -10, -10, -10), (30, 10, 10, 10))
    high, low = values-sheet.high, sheet.low-values
    ink = np.maximum(high[:, :, 1:], low[:, :, 1:]).max(axis=2)
    masks = ((ink >= 13) & (abs(values[:, :, 1:]).max(axis=2) >= 19), high[:, :, 0] >= 32, low[:, :, 0] >= 32)
    for kind, selected in enumerate(masks):
        pixels = selected & sheet.surface
        for count, (x, y, right, bottom) in _clusters(half_resolution(pixels) >= 0.5, minimum=5, opening=False):
            width, height = right-x, bottom-y
            if width*height > 900 or max(width, height) < 4 or count < 0.16*width*height:
                continue
            box = (2*x, 2*y, 2*right, 2*bottom)
            ys, xs = np.nonzero(pixels[box[1]:box[3], box[0]:box[2]])
            if len(ys) < 28:
                continue
            ys, xs = ys+box[1], xs+box[0]
            if kind:
                # With clipped blacks the grain vanishes under the carriage
                # shadow as well. This exposure cannot distinguish that shadow.
                if kind == 2 and np.quantile(current[ys, xs, 0], 0.75) < 16:
                    continue
                yield box, ys, xs, 0, (1 if kind == 1 else -1)
                continue
            directions = np.column_stack((high[ys, xs, 1:], low[ys, xs, 1:]))
            direction = int(directions.mean(axis=0).argmax())
            strength = directions[:, direction]
            if np.mean(strength >= 12) >= 0.75 and np.median(strength) >= 17:
                yield box, ys, xs, 1+direction%3, (1 if direction < 3 else -1)


def _correlation(a, b):
    a, b = a-a.mean(), b-b.mean()
    return (a @ b) / max(1, np.linalg.norm(a)*np.linalg.norm(b))


def _difference(actual, expected, axis):
    delta = actual-expected
    return delta[:, axis] if axis < 3 else delta[:, 1]-delta[:, 2]


def _opaque_interior(actual, expected, ys, xs, box, strongly_dimmed):
    """Test interior grain under a narrow strand without using its bright or dark outline."""
    x, y, right, bottom = box
    shape = (bottom-y+2, right-x+2)
    iy, ix = ys-y+1, xs-x+1
    mask = np.zeros(shape, np.uint8)
    mask[iy, ix] = 1
    core = np.asarray(Image.fromarray(mask).filter(ImageFilter.MinFilter(3)), dtype=bool)
    both = np.zeros((*shape, 2), np.float32)
    both[iy, ix] = np.column_stack((actual, expected))
    # Pair only pixels inside the feature. An illumination boundary outside the
    # pair cannot dominate either derivative, even on a narrow diagonal trace.
    gradients = []
    attenuations = []
    yy, xx = np.nonzero(core)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        used = core[yy+dy, xx+dx]
        a = both[yy[used], xx[used]]
        b = both[yy[used]+dy, xx[used]+dx]
        gradients.append(b-a)
        if strongly_dimmed:
            attenuations.append((a[:, 0]+b[:, 0])/np.maximum(8, a[:, 1]+b[:, 1]))
    differences = np.concatenate(gradients)
    if len(differences) < 14:
        return False
    measured, bare = differences.T
    if bare.std() < 1:
        return False
    if strongly_dimmed:
        # If both colour channels could be explained by local dimming, only
        # grains that would remain visible at this exposure distinguish a
        # deposit from a shadow falling across a bright marking.
        predicted = abs(bare)*np.concatenate(attenuations)
        observable = predicted >= 2
        return observable.sum() >= 12 and np.mean(abs(measured[observable]) < 0.55*predicted[observable]) >= 0.60
    return measured.std() < max(0.9, 0.18*bare.std()) or _correlation(measured, bare) < 0.70


def _confirmed(current, texture, reference, sheet, alignment, box, ys, xs, axis, sign):
    x, y, right, bottom = box
    yy, xx = np.mgrid[max(2, y-13):min(358, bottom+13), max(2, x-13):min(638, right+13)]
    visible = alignment.camera_points(xx/2, yy/2)
    observed = ((visible >= 1) & (visible < (319, 179))).all(axis=2)
    bare = sheet.surface[yy, xx] & observed & ((xx < x-2) | (xx > right+1) | (yy < y-2) | (yy > bottom+1))
    by, bx = yy[bare], xx[bare]
    held = (by//4 + bx//4) % 3 == 0
    if held.sum() < 40 or (~held).sum() < 90:
        return False
    train = np.flatnonzero(~held)
    train = train[::max(1, len(train)//300)]
    hy, hx = by[held], bx[held]
    sides = ((hy < y-1) & (hx >= x-5) & (hx < right+5), (hy > bottom) & (hx >= x-5) & (hx < right+5),
             (hx < x-1) & (hy >= y-4) & (hy < bottom+4), (hx > right) & (hy >= y-4) & (hy < bottom+4))
    for sample, empty_detail in zip(reference.inspection_samples, sheet.texture):
        fit = fit_patch(sample.levels, by[train], bx[train], current[by[train], bx[train]])
        if np.any(abs(fit[-1]) > (40, 25, 25)):
            return False
        # Verify the same local alignment on unseen patches on three sides.
        empty = _interpolate(empty_detail[:, :, None], hy+fit[2], hx+fit[1])[:, 0]
        measured = texture[hy, hx]
        textured = [side.sum() >= 12 and min(empty[side].std(), measured[side].std()) >= 2
                    and _correlation(empty[side], measured[side]) >= 0.55 for side in sides]
        supported = sum(textured)
        if supported < 2:
            return False
        previous = patch_prediction(sample.levels, fit, hy, hx)
        if supported == 2:
            # A genuinely smooth flank has no grain to register. Two textured
            # sides locate the patch. A third, smooth side must reproduce the
            # exposed sheet in both luminance and colour on its held-out pixels.
            error = abs(current[hy, hx]-previous)
            smooth = any(not matched and side.sum() >= 18 and empty[side].std() < 2.5 and measured[side].std() < 4
                         and np.all(np.quantile(error[side], 0.85, axis=0) <= (8, 6, 6))
                         for side, matched in zip(sides, textured))
            if not smooth:
                return False
        core = patch_prediction(sample.levels, fit, ys, xs)
        light_error = abs(current[hy, hx, 0]-previous[:, 0])
        bound = np.quantile(light_error, 0.93)
        difference = abs(current[ys, xs, 0]-core[:, 0])
        if np.quantile(difference, 0.75) < bound+4 or np.mean(difference > max(11, 1.5*bound)) < 0.18:
            return False
        change = sign*_difference(current[ys, xs], core, axis)
        surroundings = sign*_difference(current[hy, hx], previous, axis)
        if np.median(change) < max(17 if axis else 29, np.quantile(surroundings, 0.93)+13):
            return False
        if axis == 0:
            actual = current[ys, xs]
            attenuation = actual[:, 0]/np.maximum(8, core[:, 0])
            tint = abs(actual[:, 1:] - core[:, 1:]*attenuation[:, None]).max(axis=1)
            strongly_dimmed = sign < 0 and np.median(attenuation) < 0.35 and np.quantile(tint, 0.7) < 5
            if not _opaque_interior(actual[:, 0], core[:, 0], ys, xs, box, strongly_dimmed):
                return False
    return True


def measured_deposits(rectified, reference, sheet, alignment):
    current = _sensor_levels(rectified)
    texture = _texture_detail(current[:, :, 0].astype(np.float32))
    material = np.zeros((180, 320), bool)
    pigment = material.copy()
    regions = []
    for box, ys, xs, axis, sign in _proposals(current, reference, sheet):
        x, y, right, bottom = box
        center = alignment.camera_points((x+right)/4, (y+bottom)/4)
        if not alignment.near(*center) or material[ys//2, xs//2].mean() > 0.5:
            continue
        corners = alignment.camera_points(np.array((x, right, right, x))/2, np.array((y, y, bottom, bottom))/2)
        if np.any((corners < 0) | (corners >= (320, 180))):
            continue
        if _confirmed(current, texture, reference, sheet, alignment, box, ys, xs, axis, sign):
            material[ys//2, xs//2] = True
            if axis:
                pigment[ys//2, xs//2] = True
            regions.append(tuple(v/2 for v in box))
            if len(regions) == 4:
                break
    return regions, material, pigment


def retained_deposits(previous, image, earlier, current):
    """Compare every independently observed small deposit at its physical sheet coordinates."""
    if (earlier.evidence.get("signal") != "registered deposit" or current.evidence.get("signal") != "registered deposit"
            or earlier.evidence.get("reference") != current.evidence.get("reference")):
        return None

    def on_sheet(frame, view):
        forward = np.asarray(view.evidence["sheet_affine_320"]).copy()
        mask = Image.fromarray(view.foreground.astype(np.uint8)).transform(
            (320, 180), Image.Transform.AFFINE, forward.ravel(), Image.Resampling.NEAREST)
        forward[:, 2] *= 2
        native = frame.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR)
        native = native.transform((640, 360), Image.Transform.AFFINE, forward.ravel(), Image.Resampling.BILINEAR)
        return np.asarray(mask, dtype=bool), half_resolution(_sensor_levels(native))

    old, before = on_sheet(previous, earlier)
    new, after = on_sheet(image, current)
    near = np.asarray(Image.fromarray(new.astype(np.uint8)).filter(ImageFilter.MaxFilter(3)), dtype=bool)
    groups = _clusters(old, opening=False, minimum=1)
    if not groups:
        return None
    for _, (x, y, right, bottom) in groups:
        area = np.s_[y:bottom, x:right]
        part = old[area]
        if np.mean(near[area][part]) < 0.94 or np.mean(new[area][part]) < 0.65:
            return None
        # A nearby feature of another colour or a fragment remaining at the
        # old location does not establish that the earlier deposit is intact.
        error = abs(after[area][part] - before[area][part])
        if np.any(np.quantile(error, 0.85, axis=0) > (18, 12, 12)) or np.any(np.median(error, axis=0) > (9, 7, 7)):
            return None
    return {"status": "clear", "score": 0.0, "reason": "The earlier deposits remain visible at their measured sheet coordinates",
            "evidence": {"compared_deposits": len(groups), "previous_pixels": int(old.sum())}}
