"""Verify the image position of a calibrated plate from its own visible texture."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter

from .clearance import _interpolate, _sensor_levels
from .geometry import BedView, _clusters
from .photo import _interior, _match_chamber, _outside_chamber
from .print_material import _half, _texture_detail


@dataclass(frozen=True)
class PlateAlignment:
    # Forward matrix from the reference sheet to the camera, in 320 x 180 coordinates.
    forward: np.ndarray
    inverse: np.ndarray
    anchors: np.ndarray
    error: float
    checks: int

    def rectify(self, image: Image.Image) -> Image.Image:
        matrix = self.forward[:2].copy()
        matrix[:, 2] *= 2
        return image.transform((640, 360), Image.Transform.AFFINE, matrix.ravel(), Image.Resampling.BILINEAR)

    def on_camera(self, mask):
        image = Image.fromarray(mask.astype(np.uint8))
        return np.asarray(image.transform((320, 180), Image.Transform.AFFINE, self.inverse[:2].ravel(),
                                          Image.Resampling.NEAREST), dtype=bool)

    def camera_points(self, x, y):
        return np.stack((x, y, np.ones_like(x)), axis=-1) @ self.forward[:2].T

    def camera_box(self, box, image_size):
        x, y, right, bottom = box
        points = self.camera_points(np.array((x, right, right, x)), np.array((y, y, bottom, bottom)))
        bounds = np.r_[points.min(axis=0), points.max(axis=0)]
        return [int(np.clip(round(value*image_size[i % 2]/(180 if i % 2 else 320)), 0, image_size[i % 2]))
                for i, value in enumerate(bounds)]

    def near(self, x, y):
        # Local conclusions need measured texture in this part of the image.
        return bool(np.any(((self.anchors[:, 0] - x)/65)**2 + ((self.anchors[:, 1] - y)/36)**2 <= 1))

    def camera_view(self, measured, frame, image_size, evidence):
        x, y = np.asarray(measured.evidence["polygon"]).T / 2
        polygon = self.camera_points(x, y)
        coordinates = polygon * (np.asarray(image_size) / (320, 180))
        old_y, old_x = np.nonzero(measured.surface_mask((320, 180)))
        projected = self.camera_points(old_x, old_y)
        coverage = np.mean(((projected >= 0) & (projected < (320, 180))).all(axis=1))
        vertical = (polygon[:, 1] - y)*image_size[1]/180
        details = {**measured.evidence, **evidence, "polygon": coordinates.round().astype(int).tolist(),
                   "pose_source": "matched sheet texture", "texture_anchors": len(self.anchors),
                   "validation_anchors": self.checks, "median_anchor_error_px": round(2*self.error, 2),
                   "sheet_affine_320": self.forward[:2].round(5).tolist(), "full_bed": False,
                   "coverage": round(float(coverage), 3),
                   "shift_px": round(float(np.median(vertical[y >= np.quantile(y, 0.75)]))),
                   "rear_shift_px": round(float(np.median(vertical[y <= np.quantile(y, 0.25)])))}
        details.pop("empty_surface", None)
        details.pop("empty_view", None)
        view = BedView(image_size, details, self.on_camera(measured.foreground), self.on_camera(measured.pigment),
                       frame.chroma, self.on_camera(measured.exposed))
        details["surface_pixels"] = int(view.surface_mask((320, 180)).sum())
        return view


def _tile_matches(reference, rows, current):
    template = _texture_detail(_half(reference.native_levels[:, :, 0])[rows])
    mask = reference.mask[rows]
    windows = sliding_window_view(current, (15, 15))
    matches = []
    for cy in range(72, 174, 13):
        for cx in range(17, 306, 21):
            y, x = cy - 7, cx - 7
            valid = mask[y:y+15, x:x+15]
            if valid.mean() < 0.78:
                continue
            patch = template[y:y+15, x:x+15][valid]
            patch = patch - patch.mean()
            energy = np.linalg.norm(patch)
            if energy < 1.6*np.sqrt(len(patch)):
                continue
            y0, y1 = max(0, y-8), min(windows.shape[0], y+9)
            x0, x1 = max(0, x-10), min(windows.shape[1], x+11)
            trials = windows[y0:y1, x0:x1][:, :, valid]
            trials = trials - trials.mean(axis=2, keepdims=True)
            scores = (trials*patch).sum(axis=2) / np.maximum(1, energy*np.linalg.norm(trials, axis=2))
            iy, ix = np.unravel_index(scores.argmax(), scores.shape)
            peak = scores[iy, ix]
            if peak < 0.57:
                continue
            scores[max(0, iy-2):iy+3, max(0, ix-2):ix+3] = -1
            if peak - scores.max() >= 0.09:
                matches.append((cx, cy, ix+x0-x, iy+y0-y, peak))
    return np.asarray(matches)


def _consensus(points):
    if len(points) < 8:
        return None
    xy = np.column_stack((points[:, 0]/100, points[:, 1]/70, np.ones(len(points))))
    displacement = points[:, 2:4]
    # Reserve dispersed matches to verify the geometry before using it on a part.
    control = np.arange(len(points)) % 4 == 2
    train = np.flatnonzero(~control)
    if len(train) <= 11:
        triples = np.array(list(combinations(train, 3)))
    else:
        generator = np.random.default_rng(413)
        triples = np.array([generator.choice(train, 3, replace=False) for _ in range(90)])
    triples = triples[abs(np.linalg.det(xy[triples])) > 0.04]
    if not len(triples):
        return None
    models = np.linalg.solve(xy[triples], displacement[triples])
    distances = np.linalg.norm(xy[train] @ models - displacement[train], axis=2)
    agreement = (distances <= 1.7) @ points[train, 4]
    chosen = train[distances[np.argmax(agreement - 0.03*np.minimum(distances, 5).sum(axis=1))] <= 1.7]
    if len(chosen) < 5:
        return None
    fit = np.linalg.lstsq(xy[chosen], displacement[chosen], rcond=None)[0]
    errors = np.linalg.norm(xy @ fit - displacement, axis=1)
    kept = errors <= 1.7
    checks = int(np.count_nonzero(control & kept))
    if checks < max(2, 0.6*control.sum()) or kept.mean() < 0.65:
        return None
    locations = points[kept, :2]
    if np.ptp(locations[:, 0]) < 64 or np.ptp(locations[:, 1]) < 24:
        return None
    fit = np.linalg.lstsq(xy[kept], displacement[kept], rcond=None)[0]
    return fit, points[kept, :2] + displacement[kept], float(np.median(errors[kept])), checks


def align_plate(reference, registration, current_detail):
    _, back, front, _ = registration
    stretch = 1 + (front-back)/reference.depth
    if not 0.65 <= stretch <= 1.45:
        return None
    rows = np.rint(reference.back + (np.arange(180)-reference.back-back)/stretch).astype(int).clip(0, 179)
    consensus = _consensus(_tile_matches(reference, rows, current_detail))
    if consensus is None:
        return None
    coefficients, measured, error, checks = consensus
    correction = np.eye(3)
    correction[:2] += np.stack((coefficients[0]/100, coefficients[1]/70, coefficients[2])).T
    if np.max(abs(correction[:2, :2] - np.eye(2))) > 0.25:
        return None
    initial = np.array(((1., 0., 0.), (0., stretch, reference.back*(1-stretch)+back), (0., 0., 1.)))
    forward = correction @ initial
    return PlateAlignment(forward, np.linalg.inv(forward), measured, error, checks)


def _retains_sheet_grain(part, left, top, detail, expected):
    # A cast shadow can have sharp boundaries on two sides while the exact
    # same grains remain in its interior. Exclude its edge before comparing.
    padded = Image.fromarray(np.pad(part, 4).astype(np.uint8))
    for window in (9, 5):
        ys, xs = np.nonzero(np.asarray(padded.filter(ImageFilter.MinFilter(window)))[4:-4, 4:-4])
        if len(xs) >= 24:
            break
    if len(xs) < 24:
        return False
    ys, xs = ys+top, xs+left
    current = detail[ys, xs]
    current = current-current.mean()
    if current.std() < 0.8:
        return False
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            bare = expected[(ys+dy).clip(0, 179), (xs+dx).clip(0, 319)]
            bare = bare-bare.mean()
            if bare.std() >= 1.8 and current @ bare >= 0.78*np.linalg.norm(current)*np.linalg.norm(bare):
                return True
    return False


def parked_material(frame, reference, alignment, measured, initial, image_size, basis, detail):
    """Recheck a coarse foreground against the empty exposure at its measured pose."""
    chamber = _match_chamber(frame, reference)
    if chamber is None or chamber.side_error > 12:
        return None
    outside = _outside_chamber(frame, [chamber])
    camera = alignment.camera_view(measured, frame, image_size, {"basis": basis})
    visible = camera.surface_mask((320, 180)) & ~outside
    foreground = camera.foreground & visible
    bare = camera.exposed & visible
    if bare.sum() < 80:
        return None
    expected = np.asarray(Image.fromarray(reference.frame.tone).transform(
        (320, 180), Image.Transform.AFFINE, alignment.inverse[:2].ravel(), Image.Resampling.BILINEAR))
    grain = _texture_detail(_half(reference.native_levels[:, :, 0])).astype(np.float32)
    expected_grain = np.asarray(Image.fromarray(grain).transform(
        (320, 180), Image.Transform.AFFINE, alignment.inverse[:2].ravel(), Image.Resampling.BILINEAR))
    boxes = []
    selected = 0
    for mass, (x, y, right, bottom) in _clusters(foreground, minimum=36):
        area = np.s_[y:bottom, x:right]
        part = foreground[area]
        if (min(right-x, bottom-y) < 4 or mass < 0.23*part.size or
                not alignment.near((x+right)/2, (y+bottom)/2)):
            continue
        # Both the original and the independently rectified comparison must
        # locate material here. A clipped side alone cannot support a decision.
        if np.count_nonzero(part & initial.foreground[area]) < 0.62*mass:
            continue
        ys, xs = np.nonzero(part)
        ys, xs = ys+y, xs+x
        ring = np.s_[max(0, y-5):bottom+5, max(0, x-6):right+6]
        exposed = bare[ring]
        if exposed.sum() < max(24, 0.16*mass):
            continue
        shift = np.median((frame.tone[ring]-expected[ring])[exposed])
        delta = frame.tone[ys, xs]-expected[ys, xs]-shift
        contrast = np.median(delta)
        if abs(contrast) < 23 or np.mean(np.sign(contrast)*delta >= 15) < 0.75:
            continue
        sides = (np.s_[max(0, y-5):y, max(0, x-3):right+3], np.s_[bottom:bottom+5, max(0, x-3):right+3],
                 np.s_[y:bottom, max(0, x-6):x], np.s_[y:bottom, right:right+6])
        level = np.median(frame.tone[ys, xs])
        supported = 0
        for side in sides:
            available = bare[side]
            if available.sum() >= max(10, 0.35*available.size):
                difference = level - np.median(frame.tone[side][available])
                supported += int(np.sign(contrast)*difference >= 15)
        if supported >= 2 and not _retains_sheet_grain(part, x, y, detail, expected_grain):
            boxes.append([round(v * image_size[i % 2]/(180 if i % 2 else 320))
                          for i, v in enumerate((x, y, right, bottom))])
            selected += mass
        if len(boxes) == 4:
            break
    if not boxes:
        return None
    camera.evidence.update(signal="registered material", regions=boxes, material_pixels=selected)
    return {"status": "candidate", "score": round(selected / camera.evidence["surface_pixels"], 5),
            "reason": "The material differs from the aligned empty sheet and exposed plate on two visible sides",
            "evidence": camera.evidence}, camera


def _observed_front(reference, aligned_tone):
    """Locate the front seam where the same downward transition spans neighbouring columns."""
    expected = reference.frame.tone
    front = np.where(reference.mask, np.arange(180)[:, None], -1).max(axis=0)
    offsets = np.arange(-3, 16)
    cols = np.arange(320)
    rows = offsets[:, None] + front
    valid = (rows >= 5) & (rows < 174) & (front >= 0)
    rows = rows.clip(5, 173)
    old_edge = expected[rows-2, cols] - expected[rows+2, cols]
    new_edge = aligned_tone[rows-2, cols] - aligned_tone[rows+2, cols]
    strength = np.minimum(old_edge, new_edge)
    below = sum(aligned_tone[(rows+d).clip(0, 179), cols] for d in (4, 6, 8)) / 3
    possible = valid & (strength > 17) & (below < aligned_tone[rows-3, cols] - 18)
    unmarked = possible & ~reference.markings[rows-4, cols]
    clean = np.where(unmarked, strength, -1)
    best = clean.argmax(axis=0)
    reliable = clean[best, cols] > 0
    edges = np.full(320, np.nan)
    for x in range(3, 317):
        band = slice(max(0, x-30), min(320, x+31))
        values = offsets[best[band][reliable[band]]]
        if len(values) < 10:
            continue
        typical = np.median(values)
        if np.count_nonzero(abs(values-typical) <= 2) < max(9, 0.70*len(values)):
            continue
        supported = possible[:, x] & (abs(offsets-typical) <= 2.5)
        if supported.any():
            edges[x] = front[x] + offsets[np.argmax(np.where(supported, strength[:, x], -1))]
    return edges


def explains_foreground(alignment, reference, rectified, measured, prior, regions):
    """Check the pixels which actually triggered the previous coarse alarm after registration."""
    if not regions or prior is None or measured.exposed.sum() < 80:
        return False
    source = np.dstack((reference.frame.tone, reference.frame.chroma))
    current = np.dstack((rectified.tone, rectified.chroma))
    bias = np.median((current-source)[measured.exposed], axis=0).clip((-24, -10, -10), (24, 10, 10))
    normalized = current - bias
    front = None
    for box in regions:
        x, y, right, bottom = [round(v * ((180/prior.size[1]) if i % 2 else (320/prior.size[0])))
                               for i, v in enumerate(box)]
        x, y, right, bottom = max(0, x), max(0, y), min(320, right), min(180, bottom)
        yy, xx = np.nonzero(prior.foreground[y:bottom, x:right])
        if len(yy) < 4 or not alignment.near((x+right)/2, (y+bottom)/2):
            return False
        points = np.column_stack((xx+x, yy+y, np.ones_like(xx))) @ alignment.inverse[:2].T
        rx, ry = points.round().astype(int).T
        if np.any((rx < 1) | (rx > 318) | (ry < 2) | (ry > 177)):
            return False
        observed = normalized[ry, rx]
        # A one-cell neighbourhood covers residual subpixel error on a strong edge.
        close = np.zeros(len(ry), dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                error = abs(source[ry+dy, rx+dx] - observed)
                close |= (error[:, 0] <= 18) & (error[:, 1:].max(axis=1) <= 16)
        # A fraction of a sensor pixel changes the apparent brightness of a
        # steep printed legend. Corroborate its edge direction in both images
        # before comparing intermediate positions along that same edge.
        check = ~close & reference.markings[ry, rx]
        if check.any():
            y0, x0 = ry[check], rx[check]
            old_gradient = np.stack((source[y0+1, x0, 0]-source[y0-1, x0, 0],
                                     source[y0, x0+1, 0]-source[y0, x0-1, 0]), axis=-1)
            new_gradient = np.stack((current[y0+1, x0, 0]-current[y0-1, x0, 0],
                                     current[y0, x0+1, 0]-current[y0, x0-1, 0]), axis=-1)
            product = np.linalg.norm(old_gradient, axis=1)*np.linalg.norm(new_gradient, axis=1)
            matching = (product >= 22**2) & ((old_gradient*new_gradient).sum(axis=1) > 0.94*product)
            ids = np.flatnonzero(check)[matching]
            for dy in (-0.5, 0, 0.5):
                for dx in (-0.5, 0, 0.5):
                    error = abs(_interpolate(source, ry[ids]+dy, rx[ids]+dx)-observed[ids])
                    close[ids] |= (error[:, 0] <= 16) & (error[:, 1:].max(axis=1) <= 12)
        if close.all():
            continue
        if front is None:
            front = _observed_front(reference, rectified.tone)
        relative = ry - front[rx]
        falling = np.minimum(reference.frame.tone[ry-2, rx]-reference.frame.tone[ry+2, rx],
                             rectified.tone[ry-2, rx]-rectified.tone[ry+2, rx]) > 18
        # The manual surface mask can finish inside the plate. Exclude only the
        # measured seam and the narrow fascia below it, where both images show it.
        rim = ((relative >= 1) & (relative <= 15)) | ((abs(relative) <= 2) & falling)
        similar_colour = abs(observed[:, 1:]-source[ry, rx, 1:]).max(axis=1) <= 16
        # A fresh tab or strand can lie across the seam. A distinct new lateral
        # edge in the camera image keeps that region under review.
        for offset in (-8, 8):
            nx = (rx+offset).clip(0, 319)
            valid = np.isfinite(front[nx]) & np.isfinite(front[rx])
            delta_y = np.where(valid, front[nx]-front[rx], 0)
            ny = (ry+np.rint(delta_y).astype(int)).clip(0, 179)
            contrast = abs(rectified.tone[ry, rx] - rectified.tone[ny, nx])
            before = abs(reference.frame.tone[ry, rx] - reference.frame.tone[ny, nx])
            rim &= ~(valid & (contrast > np.maximum(25, before+16)))
        if not np.all(close | (rim & similar_colour)):
            return False
    return True


def fit_patch(sample, ys, xs, target):
    """Fit local translation and exposure using only the supplied bare surround."""
    def trial(dx, dy):
        previous = _interpolate(sample, ys+dy, xs+dx)
        mean = previous[:, 0].mean()
        level = previous[:, 0] - mean
        gains = ((level @ (target-previous))/max(1, level@level)).clip((-0.50, -0.35, -0.35), (0.75, 0.35, 0.35))
        bias = np.median(target-previous-level[:, None]*gains, axis=0)
        errors = abs(target-previous-level[:, None]*gains-bias)
        cost = np.median(errors[:, 0]) + 0.35*np.quantile(errors[:, 0], 0.85) + 0.32*np.median(errors[:, 1:].max(axis=1))
        return cost, dx, dy, mean, gains, bias

    best = min((trial(dx, dy) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)), key=lambda t: t[0])
    for step in (0.5, 0.25):
        _, x0, y0, *_ = best
        best = min((trial(x0+dx, y0+dy) for dx in (-step, 0, step) for dy in (-step, 0, step)), key=lambda t: t[0])
    return best


def patch_prediction(sample, fit, y, x):
    _, dx, dy, mean, gains, bias = fit
    old = _interpolate(sample, y+dy, x+dx)
    return old + (old[:, 0, None]-mean)*gains + bias


def explains_trace(image, alignment, reference, boxes):
    """Verify every reported trace against native empty-sheet detail using an independent surround."""
    data = _sensor_levels(image).astype(np.float32)
    sample = reference.native_levels
    for box in boxes:
        x, y, right, bottom = box
        if not alignment.near((x+right)/4, (y+bottom)/4):
            return False
        coords = np.array(((x, y, 2), (right, y, 2), (right, bottom, 2), (x, bottom, 2)))
        mapped = coords @ alignment.inverse[:2].T
        left, top = np.floor(mapped.min(axis=0)).astype(int)
        end_x, end_y = np.ceil(mapped.max(axis=0)).astype(int)
        if left < 6 or top < 6 or end_x > 634 or end_y > 354 or (end_x-left)*(end_y-top) > 4000:
            return False
        yy, xx = np.mgrid[max(6, top-16):min(354, end_y+16), max(6, left-16):min(634, end_x+16)]
        core = (xx >= left) & (xx < end_x) & (yy >= top) & (yy < end_y)
        margin = (xx < left-2) | (xx > end_x+2) | (yy < top-2) | (yy > end_y+2)
        surround = margin & reference.mask[yy//2, xx//2]
        held = (yy//5 + xx//5) % 3 == 0
        train = surround & ~held
        if train.sum() < 90 or (surround & held).sum() < 40 or core.sum() < 8:
            return False
        ys, xs, target = yy[train], xx[train], data[yy[train], xx[train]]

        fit = fit_patch(sample, ys, xs, target)
        if np.any(abs(fit[-1]) > (35, 30, 30)):
            return False
        validation = None
        for selection in (surround & held, core):
            y, x = yy[selection], xx[selection]
            prediction = patch_prediction(sample, fit, y, x)
            current = data[y, x]
            a, b = current[:, 0]-current[:, 0].mean(), prediction[:, 0]-prediction[:, 0].mean()
            corr = (a @ b)/max(1, np.linalg.norm(a)*np.linalg.norm(b))
            if min(a.std(), b.std()) < 4 or corr < 0.90:
                return False
            error = current-prediction
            if validation is None:
                validation = np.quantile(abs(error).max(axis=1), 0.98)
                if validation > 26:
                    return False
                continue
            if np.quantile(abs(error).max(axis=1), 0.98) > min(22, validation+4):
                return False
            # Even a few pixels can form a separate strand. A high-contrast
            # feature must not be averaged away by an otherwise matching box.
            if abs(error).max() > 25 or abs(error.mean(axis=0)).max() > 10:
                return False
    return bool(boxes)


def pale_regions(rectified_image, reference, measured, alignment):
    """Measure compact pale extrusion at camera resolution, with bare plate alongside it."""
    levels = _sensor_levels(rectified_image)
    before = reference.native_levels
    surface = _interior(reference.mask.repeat(2, 0).repeat(2, 1), 3)
    yy, xx = np.nonzero(measured.exposed[::3, ::3])
    if len(yy) < 30:
        return []
    bias = np.median(levels[yy*6, xx*6] - before[yy*6, xx*6], axis=0).clip((-24, -10, -10), (24, 10, 10))
    brightest = np.asarray(Image.fromarray(before[:, :, 0].astype(np.uint8)).filter(ImageFilter.MaxFilter(9)))
    tone = levels[:, :, 0]
    pixels = (surface & (tone >= max(86, 86+bias[0])) & (abs(levels[:, :, 1:]-bias[1:]).max(axis=2) < 25)
              & (tone-brightest-bias[0] > 28))
    groups = []
    for _, (left, top, right, bottom) in _clusters(_half(pixels) >= 0.5, opening=False, minimum=5):
        width, height = 2*(right-left), 2*(bottom-top)
        if min(width, height) < 3 or max(width, height) < 8 or width*height > 1900:
            continue
        center = alignment.camera_points((left+right)/2, (top+bottom)/2)
        if not alignment.near(*center):
            continue
        # A marking clipped by the sensor can mimic a separate bright part.
        # Its surrounding pixels must belong to the actual camera exposure.
        surround_corners = alignment.camera_points(np.array((left-3, right+3, right+3, left-3)),
                                                   np.array((top-3, top-3, bottom+3, bottom+3)))
        if np.any((surround_corners < 0) | (surround_corners >= (320, 180))):
            continue
        x, y, end_x, end_y = 2*left, 2*top, 2*right, 2*bottom
        ys, xs = np.nonzero(pixels[y:end_y, x:end_x])
        if len(xs) < max(25, 0.38*width*height):
            continue
        ys, xs = ys+y, xs+x
        light = np.median(tone[ys, xs])
        if light < 100:
            continue
        x0, y0 = max(0, x-6), max(0, y-6)
        area = np.s_[y0:min(360, end_y+6), x0:min(640, end_x+6)]
        ring = surface[area].copy()
        ring[y-y0:end_y-y0, x-x0:end_x-x0] = False
        # A near-resolution streak needs contrast against the brightest nearby
        # grains. The interior of a wider, opaque piece supplies its own support.
        background_quantile = 0.98 if len(xs) < 2.5*max(width, height) else 0.70
        if ring.sum() < 40 or light - np.quantile(tone[area][ring], background_quantile) < 35:
            continue
        surroundings = (np.s_[max(0, y-5):y, x:end_x], np.s_[end_y:end_y+5, x:end_x],
                        np.s_[y:end_y, max(0, x-5):x], np.s_[y:end_y, end_x:end_x+5])
        sides = sum(np.count_nonzero(surface[side]) >= 4
                    and light - np.median(tone[side][surface[side]]) > 25 for side in surroundings)
        bare = measured.exposed[max(0, top-5):bottom+6, max(0, left-5):right+6]
        immediate = (measured.exposed[max(0, top-3):top, left:right], measured.exposed[bottom:bottom+4, left:right],
                     measured.exposed[top:bottom, max(0, left-3):left], measured.exposed[top:bottom, right:right+4])
        supported_sides = sum(part.size >= 4 and part.mean() >= 0.50 for part in immediate)
        if sides >= 3 and supported_sides >= 2 and np.count_nonzero(bare) >= max(18, 0.24*bare.size):
            groups.append((len(xs), (left, top, right, bottom), ys//2, xs//2))
    return sorted(groups, key=lambda group: group[0], reverse=True)[:4]
