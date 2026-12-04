"""Verify that the measured coating remains visible through a local change in light."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .geometry import _clusters
from .plate_alignment import fit_patch, patch_prediction
from .print_material import _texture_detail


def _interpolate_neighbours(field, step):
    """Predict each sensor pixel from its neighbours, without using that pixel."""
    h, w = field.shape[:2]
    margin = 2*step
    padded = np.pad(field, ((margin, margin), (margin, margin)) + ((0, 0),)*(field.ndim-2), mode="edge")

    def shifted(dx, dy):
        return padded[margin+dy:margin+dy+h, margin+dx:margin+dx+w]

    estimates, variation = [], []
    for dx, dy in ((step, 0), (0, step), (step, step), (step, -step)):
        left, right = shifted(-dx, -dy), shifted(dx, dy)
        change = abs(left-right) + 0.3*(abs(left-shifted(-2*dx, -2*dy)) + abs(right-shifted(2*dx, 2*dy)))
        variation.append(change.mean(axis=2) if field.ndim == 3 else change)
        estimates.append((left+right)/2)
    chosen = np.argmin(variation, axis=0)
    return np.choose(chosen[:, :, None] if field.ndim == 3 else chosen, estimates)


def _patch(camera_box, alignment, reference, surface, data, foreground=None):
    x, y, right, bottom = camera_box
    if not alignment.near((x+right)/4, (y+bottom)/4):
        return None
    corners = np.array(((x, y, 2), (right, y, 2), (right, bottom, 2), (x, bottom, 2))) @ alignment.inverse[:2].T
    left, top = np.floor(corners.min(axis=0)).astype(int)
    end_x, end_y = np.ceil(corners.max(axis=0)).astype(int)
    if min(end_x-left, end_y-top) < 2 or (end_x-left)*(end_y-top) > 12000:
        return None
    yy, xx = np.mgrid[max(2, top-15):min(358, end_y+15), max(2, left-15):min(638, end_x+15)]
    camera = alignment.camera_points(xx/2, yy/2)
    visible = ((camera >= 1) & (camera < (319, 179))).all(axis=2) & surface[yy, xx]
    target = (camera[:, :, 0] >= x/2) & (camera[:, :, 0] < right/2) & (camera[:, :, 1] >= y/2) & (camera[:, :, 1] < bottom/2)
    core = visible & target
    claimed = target
    coverage = 0.92
    if foreground is not None:
        ix, iy = camera.round().astype(int).transpose(2, 0, 1)
        detected = target & foreground[iy.clip(0, 179), ix.clip(0, 319)]
        if detected.sum() >= 12:
            claimed, coverage = detected, 0.98
    if core.sum() < 16 or (visible & claimed).sum() < coverage*claimed.sum():
        return None
    surround = visible & ((xx < left-2) | (xx > end_x+1) | (yy < top-2) | (yy > end_y+1))
    train = surround & ((xx//4 + yy//4) % 3 != 0)
    held = surround & ~train
    ys, xs = yy[train], xx[train]
    if len(ys) < 90 or held.sum() < 40:
        return None
    stride = max(1, len(xs)//360)
    ys, xs = ys[::stride], xs[::stride]
    actual = data[yy, xx]
    options = []
    for sample in reference.inspection_samples:
        fit = fit_patch(sample.levels, ys, xs, data[ys, xs])
        if np.any(abs(fit[-1]) > (45, 34, 34)):
            continue
        expected = patch_prediction(sample.levels, fit, yy.ravel(), xx.ravel()).reshape(actual.shape)
        # A PEI coating can reflect a different mix of colours as the light
        # moves. Learn that mix on bare pixels, then check separate blocks.
        old, now = expected[train], actual[train]
        center = np.median(old, axis=0)
        values = old-center
        regularizer = np.diag((8., 7., 7.))**2 * (0.25*len(old))
        correction = np.linalg.solve(values.T@values + regularizer, values.T@(now-old)).clip(-0.6, 0.6)
        offset = np.median(now-old-values@correction, axis=0)
        expected = expected + (expected-center)@correction + offset
        outside = abs(actual[held]-expected[held])
        noise = np.quantile(outside, 0.90, axis=0)
        a = actual[:, :, 0][held] - actual[:, :, 0][held].mean()
        b = expected[:, :, 0][held] - expected[:, :, 0][held].mean()
        if min(a.std(), b.std()) < 2 or a@b < 0.72*np.linalg.norm(a)*np.linalg.norm(b):
            # A broad cast may cross part of the surround. Check local grain on
            # distinct sides when the global brightness distribution disagrees.
            fine = _texture_detail(actual[:, :, 0])
            prior = _texture_detail(expected[:, :, 0])
            sides = (yy < top-2, yy > end_y+1, xx < left-2, xx > end_x+1)
            support = 0
            for side in sides:
                used = side & held
                if used.sum() >= 20:
                    u, v = fine[used], prior[used]
                    u, v = u-u.mean(), v-v.mean()
                    support += min(u.std(), v.std()) >= 2 and u@v >= 0.60*np.linalg.norm(u)*np.linalg.norm(v)
            if support < 3:
                continue
        local_error = np.quantile(outside, 0.8, axis=0)
        # Similar error from two visits favours the pose with less resampling.
        strain = np.linalg.norm(alignment.forward[:2, :2]-np.eye(2))
        cost = float(local_error[0] + 0.25*local_error[1:].max() + 4*strain)
        options.append((cost, expected, actual, core, held, noise))
    return options if len(options) >= 2 else None


def _light_error(expected, actual, direction, noise, step, mode):
    if mode == "brightness":
        gain = (actual[:, :, 0]/np.maximum(expected[:, :, 0], 6)).clip(0.03, 3.)
        prediction = expected*_interpolate_neighbours(gain, step)[:, :, None]
    else:
        tint = (actual-expected) @ direction
        prediction = expected+_interpolate_neighbours(tint, step)[:, :, None]*direction
    return np.sqrt(np.mean(((actual-prediction)/noise)**2, axis=2)).clip(0, 5)


def _resolved_pattern(expected, actual, changed):
    """Measure registered engraving or grain using contrasts inside the affected area."""
    ys, xs = np.nonzero(changed)
    if len(ys) < 18:
        return False
    h, w = changed.shape
    contrasts, controls, blocks = [], [], []
    for dy, dx in ((1, 0), (0, 1), (2, 0), (0, 2), (2, 2), (2, -2), (3, 0), (0, 3)):
        valid = (ys >= abs(dy)+4) & (ys < h-abs(dy)-4) & (xs >= abs(dx)+4) & (xs < w-abs(dx)-4)
        y, x = ys[valid], xs[valid]
        inside = changed[y-dy, x-dx] & changed[y+dy, x+dx]
        y, x = y[inside], x[inside]
        if not len(y):
            continue
        def curvature(values, y, x):
            return values[y-dy, x-dx]+values[y+dy, x+dx]-2*values[y, x]
        now, old = curvature(actual, y, x), curvature(expected, y, x)
        resolved = (abs(now) >= 1.5) & (abs(old) >= 3)
        y, x, now, old = y[resolved], x[resolved], now[resolved], old[resolved]
        if len(y):
            contrasts.append(now*old > 0)
            controls.append(np.mean([now*curvature(expected, y+i, x+j) > 0
                                     for i, j in ((-4, 0), (4, 0), (0, -4), (0, 4))], axis=0))
            blocks.append((y//7)*w+x//7)
    if not contrasts:
        return False
    agree, wrong, tiles = np.concatenate(contrasts), np.concatenate(controls), np.concatenate(blocks)
    _, indices, counts = np.unique(tiles, return_inverse=True, return_counts=True)
    supported = (np.bincount(indices, weights=agree)/counts)[counts >= 8]
    return (len(supported) >= 3 and agree.mean() >= 0.78 and agree.mean()-wrong.mean() >= 0.17
            and np.quantile(supported, 0.25) >= 0.64)


def _deep_shadow(expected, actual, core, changed, held, noise):
    # Near the black level fine texture is unresolved. A smooth, measurable
    # penumbra and unchanged relative colour can still identify the optical
    # ambiguity without certifying the bed as empty.
    light = actual[:, :, 0]
    ratio = (light/np.maximum(expected[:, :, 0], 8)).clip(0, 2)
    if np.median(light[changed]) > 16 or np.median(ratio[changed]) > 0.35:
        return False
    edge = core & (ratio > 0.32) & (ratio < 0.82)
    if edge.sum() < 24:
        return False
    # Estimate the transmission on different sensor pixels from those used to
    # verify it. A sharp opaque outline has little resolved transition.
    smooth = _interpolate_neighbours(ratio, 2)
    dy, dx = np.gradient(smooth)
    if np.median(np.hypot(dx[edge], dy[edge])) > 0.13:
        return False
    error = abs(actual - expected*smooth[:, :, None])
    spectral = abs(actual[:, :, 1:]-expected[:, :, 1:]*ratio[:, :, None]).max(axis=2)
    if np.quantile(spectral[changed], 0.9) > max(4., min(9., np.quantile(spectral[held], 0.9))):
        return False
    return np.quantile(error[:, :, 0][changed], 0.88) <= max(5., 0.9*noise[0])


def _opaque_dark_core(expected, actual, core, noise):
    """Keep a dark insert when the sheet explains its fringe but loses its grain inside."""
    light = actual[:, :, 0]
    dim = core & (expected[:, :, 0]-light > max(15, 1.2*noise[0])) & (light < 0.65*expected[:, :, 0])
    if dim.sum() < 12:
        return False
    dark = dim & (light <= np.quantile(light[dim], 0.30)+1.5)
    centers = []
    for _, (x, y, right, bottom) in _clusters(dark, minimum=12, opening=False):
        area = np.s_[y:bottom, x:right]
        used = dark[area]
        if min(right-x, bottom-y) >= 3 and np.median(light[area][used]) >= 16:
            centers.append((area, used))
    if not centers:
        return False
    scale = np.maximum(3., noise)
    correct = _light_error(expected, actual, None, scale, 1, "brightness")
    flat = np.sqrt(np.mean(((actual-_interpolate_neighbours(actual, 1))/scale)**2, axis=2))
    alternative = np.median([_light_error(np.roll(expected, shift, axis=(0, 1)), actual, None, scale, 1, "brightness")
                             for shift in ((0, -5), (0, 5), (-5, 0), (5, 0))], axis=0)
    rounding = 0.7*np.sqrt(np.mean(1/scale**2))
    return any(correct[area][used].mean() > 1.65*flat[area][used].mean()+rounding
               and correct[area][used].mean() >= 0.9*alternative[area][used].mean() for area, used in centers)


def _grain_at_scale(expected, actual, direction, scale, changed, strongest, held, step):
    for mode in ("brightness", "colour"):
        error = _light_error(expected, actual, direction, scale, step, mode)
        correct = error[changed]
        nearby = error[held].mean()
        if np.quantile(correct, 0.90) > 1.55 or correct.mean() > max(0.58, 1.5*nearby):
            continue
        # A neighbouring patch has similar colour and roughness. The actual
        # grain must predict the held-out sensor pixels better than those decoys.
        shifted = [_light_error(np.roll(expected, (dy, dx), axis=(0, 1)), actual, direction, scale, step, mode)
                   for dy, dx in ((0, -5), (0, 5), (-5, 0), (5, 0), (-4, -3), (4, 3))]
        decoy = np.median(shifted, axis=0)
        control = decoy[changed]
        improvement = 1 - correct.mean()/max(0.04, control.mean())
        empty_improvement = 1 - nearby/max(0.04, decoy[held].mean())
        agreement = np.mean(correct < control)
        if agreement < 0.62 or improvement < max(0.13, 0.27*empty_improvement):
            continue
        plain = _interpolate_neighbours(actual, step)
        smooth = np.sqrt(np.mean(((actual[changed]-plain[changed])/scale)**2, axis=1)).clip(0, 5).mean()
        rounding = 0.7*np.sqrt(np.mean(1/scale**2))
        if correct.mean() > 1.38*smooth+rounding and not (agreement >= 0.75 and improvement >= 0.25):
            continue
        if strongest.any() and np.mean(error[strongest] > 2.0) > 0.10:
            continue
        return mode
    return None


def _shows_same_grain(expected, actual, core, held, noise):
    delta = actual-expected
    change = (abs(delta)/np.maximum((9., 9., 9.), 1.25*noise)).max(axis=2)
    strongest = core & (change > 1)
    changed = strongest
    if changed.sum() < 12:
        changed = core & (change >= np.quantile(change[core], 0.67))
    if changed.sum() < 6:
        return None
    direction = np.linalg.svd(delta[changed], full_matrices=False)[2][0]
    scale = np.maximum(3., noise)
    yy, xx = np.nonzero(core)
    width = min(np.ptp(xx)+1, np.ptp(yy)+1)
    # Compression can erase the finest coating grain. A larger area also
    # permits an independent prediction from features two or three pixels away.
    for step in range(1, min(3, max(1, width//6))+1):
        found = _grain_at_scale(expected, actual, direction, scale, changed, strongest, held, step)
        if found is not None:
            return found
    ratio = actual[:, :, 0]/np.maximum(expected[:, :, 0], 8)
    colour_error = abs(actual[:, :, 1:]-expected[:, :, 1:]*ratio[:, :, None]).max(axis=2)
    perpendicular = abs(delta-(delta@direction)[:, :, None]*direction).max(axis=2)
    brightness = np.quantile(colour_error[changed], 0.9) <= max(5., 1.25*np.quantile(colour_error[held], 0.9))
    tint = np.quantile(perpendicular[changed], 0.9) <= max(5., 1.25*np.quantile(perpendicular[held], 0.9))
    if (brightness or tint) and _resolved_pattern(expected[:, :, 0], actual[:, :, 0], changed):
        return "brightness" if brightness else "colour"
    if _deep_shadow(expected, actual, core, changed, held, noise):
        return "deep shadow"
    return None


def explained_lighting(box, registrations, foreground=None):
    """Select the bare visit using only local plate, then evaluate the reported material."""
    options = []
    for reference, surface, alignment, data in registrations:
        visits = _patch(box, alignment, reference, surface, data, foreground)
        if visits is not None:
            options.append((np.median([p[0] for p in visits]), visits, reference.name))
    if not options:
        return None
    _, visits, name = min(options, key=lambda item:item[0])
    modes = []
    for patch in sorted(visits, key=lambda p:p[0]):
        mode = _shows_same_grain(*patch[1:])
        if mode and not _opaque_dark_core(patch[1], patch[2], patch[3], patch[5]):
            modes.append(mode)
        if len(modes) >= 2:
            return {"reference": name, "change": modes[0], "empty_visits": len(modes)}
    return None


def remove_lighting_regions(result, view, size, remaining, explained):
    """Keep the other reported material and update the masks used for temporal comparison."""
    excluded = np.zeros((180, 320), bool)
    retained = np.zeros_like(excluded)
    for regions, mask in (([v["region"] for v in explained], excluded), (remaining, retained)):
        for box in regions:
            x, y, right, bottom = [round(v*(180 if i%2 else 320)/size[i%2]) for i, v in enumerate(box)]
            mask[max(0, y):min(180, bottom), max(0, x):min(320, right)] = True
    excluded &= ~retained
    support = excluded | retained
    if view is not None:
        support &= view.foreground
    details = {**(view.evidence if view else {}), **result["evidence"], "regions": remaining,
               "illumination_regions": explained}
    details.pop("material_pixels", None)
    if "matte_boxes" in details:
        details["matte_boxes"] = [box for box in details["matte_boxes"] if box in remaining]
        details["matte_face_regions"] = len(details["matte_boxes"])
    details.pop("native_colour_regions", None)
    if not remaining:
        details.pop("signal", None)
        details.pop("empty_surface", None)
        details.pop("empty_view", None)
    if view is not None:
        view = replace(view, evidence=details, foreground=view.foreground & ~excluded,
                       pigment=view.pigment & ~excluded, exposed=view.exposed & ~excluded)
    if not remaining:
        return {"status": "unavailable", "score": None, "evidence": details,
                "reason": "Only a change in illumination is supported in the measured regions"}, view
    weight = (support & retained).sum()/max(1, support.sum())
    score = result.get("score")
    return {**result, "score": round(float(score*weight), 5) if score is not None else None, "evidence": details}, view
