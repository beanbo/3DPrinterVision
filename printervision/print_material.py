"""Local evidence of a print on a registered plate while the carriage is moving.

Colour and calibration detail use 640 × 360 camera pixels. Surface masks and
contour matches use the same 320 × 180 grid as the occupancy model.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image, ImageFilter

from .clearance import _sensor_levels
from .geometry import BedView, _clusters
from .photo import _interior


def _half(values):
    return values.reshape(180, 2, 320, 2, *values.shape[2:]).mean(axis=(1, 3))


def _reference_rows(view, reference, height):
    rear, front = (view.evidence[k] * 180 / view.size[1] for k in ("rear_shift_px", "shift_px"))
    stretch = 1 + (front - rear) / reference.depth
    scale = height / 180
    return np.rint(scale * (reference.back + (np.arange(height)/scale - reference.back - rear)/stretch)).astype(int).clip(0, height-1)


def _native_image(image):
    rgb = image.convert("RGB")
    return rgb if rgb.size == (640, 360) else rgb.resize((640, 360), Image.Resampling.BILINEAR)


def plausible_coating_grain(image, box):
    """Distinguish a small secondary colour hint from a newly verified solid feature."""
    x, y, right, bottom = [round(v * (360/image.height if i % 2 else 640/image.width)) for i, v in enumerate(box)]
    if (right-x)*(bottom-y) > 230 or min(right-x, bottom-y) < 2:
        return False
    left, top = max(x-9, 0), max(y-9, 0)
    sample = _native_image(image).crop((left, top, min(640, right+9), min(360, bottom+9)))
    levels = _sensor_levels(sample)
    core = np.zeros(levels.shape[:2], dtype=bool)
    core[y-top:bottom-top, x-left:right-left] = True
    if core.sum() < 12 or (~core).sum() < 60:
        return False
    patch, ring = levels[core], levels[~core]
    light = np.quantile(patch[:, 0], (0.35, 0.65)) - np.quantile(ring[:, 0], (0.35, 0.65))
    center = np.median(patch[:, 1:], axis=0) - np.median(ring[:, 1:], axis=0)
    direction = center/max(1, np.linalg.norm(center))
    if abs(light).max() > 8 or np.median(patch[:, 1:] @ direction) > np.quantile(ring[:, 1:] @ direction, 0.9) + 4:
        return False
    grey = sample.convert("L")
    grain = abs(np.asarray(grey, dtype=np.int16) - np.asarray(grey.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.int16))
    exterior = np.median(grain[~core])
    return bool(exterior >= 4 and 0.62*exterior <= np.median(grain[core]) <= 1.65*exterior)


def _explained(levels, reference, mapped, bias, rows, cols):
    if not len(rows):
        return False
    step = max(1, len(rows)//900)
    rows, cols = rows[::step], cols[::step]
    target = levels[rows, cols] - bias
    old_y = mapped[rows]
    for dy in (0, -2, 2, -4, 4):
        for dx in (0, -2, 2, -4, 4):
            expected = reference.native_levels[(old_y + dy).clip(0, 359), (cols + dx).clip(0, 639)]
            difference = abs(target - expected)
            matches = (difference[:, 0] <= 16) & (difference[:, 1:].max(axis=1) <= 15)
            if matches.mean() >= 0.86 and np.quantile(difference.max(axis=1), 0.95) < 33:
                return True
    return False


def _native_bias(levels, view, reference, mapped):
    y, x = np.nonzero(view.exposed[::3, ::3])
    if not len(y):
        return np.zeros(3)
    y, x = 6*y, 6*x
    return np.median(levels[y, x] - reference.native_levels[mapped[y], x], axis=0).clip((-24, -10, -10), (24, 10, 10))


def _same_pattern(expected, actual, core=None):
    if len(expected) < 12 or (core is not None and not core.any()):
        return False
    features = ((expected[:, 0], actual[:, 0]),
                (np.linalg.norm(expected[:, 1:], axis=1), np.linalg.norm(actual[:, 1:], axis=1)))
    for before, after in features:
        original, observed = before - before.mean(), after - after.mean()
        power = float(original @ original)
        if power < 36 * len(original):
            return False
        gain = float(original @ observed) / power
        corr = gain * np.sqrt(power) / max(1, np.linalg.norm(observed))
        if not (0.50 <= gain <= 1.65 and corr >= 0.88):
            return False
        tolerance = max(16, min(25, 0.75 * np.std(after))) if corr >= 0.92 else 16
        residual = abs(observed - gain*original)
        if np.quantile(residual, 0.90) > tolerance or (core is not None and np.quantile(residual[core], 0.80) > tolerance):
            return False
    return True


def explained_regions(image, frame, view, reference, boxes):
    """Only withdraw a former alarm when the measured sheet explains its regions."""
    if not boxes:
        return False
    levels = _sensor_levels(_native_image(image))
    mapped = _reference_rows(view, reference, 360)
    bias = _native_bias(levels, view, reference, mapped)
    sheet = view.surface_mask((320, 180))
    front = np.where(sheet, np.arange(180)[:, None], -1).max(axis=0)
    coarse_rows = _reference_rows(view, reference, 180)
    earlier = np.dstack((reference.frame.tone[coarse_rows], reference.frame.chroma[coarse_rows]))
    current = np.dstack((frame.tone, frame.chroma))
    for box in boxes:
        x, y, right, bottom = [round(v * (360/image.height if i % 2 else 640/image.width)) for i, v in enumerate(box)]
        for top in range(max(0, y), min(360, bottom), 32):
            for left in range(max(0, x), min(640, right), 32):
                yy, xx = np.mgrid[top:min(top+32, bottom, 360), left:min(left+32, right, 640)]
                above_front = (front[xx//2] < 0) | (yy//2 <= front[xx//2])
                if not above_front.any():
                    continue
                if _explained(levels, reference, mapped, bias, yy[above_front], xx[above_front]):
                    continue
                rows, cols = yy[above_front]//2, xx[above_front]//2
                difference = abs(current[rows, cols] - earlier[rows, cols] - bias)
                if np.quantile(difference.max(axis=1), 0.94) <= 13:
                    continue
                # The hue of an iridescent sheet changes with illumination. Both
                # the brightness pattern and colour-strength pattern must still
                # have their measured shape in each local patch.
                area = np.s_[max(0, top//2-4):min(180, yy.max()//2+5),
                             max(0, left//2-4):min(320, xx.max()//2+5)]
                valid = sheet[area]
                if valid.sum() < 30 or not _same_pattern(earlier[area][valid], current[area][valid]):
                    return False
    return True


def _printed_colour(levels, surface, empty_colour, markings):
    tone, colour = levels[:, :, 0], levels[:, :, 1:]
    native_surface = surface.repeat(2, axis=0).repeat(2, axis=1)
    if not native_surface.any():
        return []
    bias = np.median(colour[native_surface], axis=0)
    balanced = colour - bias
    r, b = np.moveaxis(colour, -1, 0)
    saturation = np.maximum(np.maximum(abs(r), abs(b)), abs(r - b))
    coloured = native_surface & (saturation >= 20) & (tone >= 15)
    component_mask = _half(coloured) >= 0.55
    front = np.where(surface, np.arange(180)[:, None], -1).max(axis=0)
    found = []
    for count, (x, y, right, bottom) in _clusters(component_mask, opening=False, minimum=5):
        x, y, right, bottom = 2*x, 2*y, 2*right, 2*bottom
        width, height = right - x, bottom - y
        if min(width, height) < 2 or width * height > 4500 or 4*count < 0.22 * width * height:
            continue
        left, top = max(0, x-8), max(0, y-8)
        ring = np.s_[top:min(360, bottom+8), left:min(640, right+8)]
        surround = native_surface[ring].copy()
        surround[y-top:bottom-top, x-left:right-left] = False
        if surround.sum() < 36:
            continue
        rows, cols = np.nonzero(coloured[y:bottom, x:right])
        rows, cols = rows + y, cols + x
        if len(rows) < 35 or np.mean(markings[rows//2, cols//2]) > 0.35:
            continue
        # A narrow fringe following the front metal lip can be coloured by the
        # lens. Its colour alone cannot establish filament along that same edge.
        along_front = front[cols//2] - rows//2
        if (width > 2.4 * height and np.all(front[cols//2] < 175)
                and np.median(along_front) <= 10 and np.ptp(np.percentile(along_front, (10, 90))) <= 4):
            continue
        patch = balanced[rows, cols]
        center = np.median(patch, axis=0)
        if np.mean(np.linalg.norm(patch - center, axis=1) < 14) < 0.65:
            continue
        # Compare the same two channels in the patch and the surrounding surface.
        channels = np.array((center[0], 0, center[1]))
        high, low = channels.argmax(), channels.argmin()
        direction = np.array((int(high == 0)-int(low == 0), int(high == 2)-int(low == 2)))
        strength = float(center @ direction - np.quantile(balanced[ring][surround] @ direction, 0.73))
        if strength < 14 or np.median(abs(patch - empty_colour[rows//2, cols//2]).max(axis=1)) < 14:
            continue
        # A PEI speckle can be strongly coloured. The printed feature must also
        # have a coherent light or dark edge relative to that same local background.
        patch_light = np.quantile(tone[rows, cols], (0.50, 0.75))
        bare_light = np.quantile(tone[ring][surround], (0.50, 0.75))
        delta = patch_light - bare_light
        solid = len(rows) >= 52 and strength >= 17 and (
            (np.all(delta >= 10) and delta.max() >= 20) or (np.all(delta <= -10) and delta.min() <= -20))
        if not solid:
            if max(width, height) < 12 or delta[0] < 17:
                continue
            variances = np.linalg.eigvalsh(np.cov(np.stack((cols, rows))))
            if variances[1] < 7 * max(0.1, variances[0]):
                continue
            ridge = np.zeros(len(rows), dtype=np.int16)
            for dy, dx in ((0, 3), (3, 0), (2, 2), (2, -2)):
                sides = np.maximum(tone[rows + dy, cols + dx], tone[rows - dy, cols - dx])
                ridge = np.maximum(ridge, tone[rows, cols] - sides)
            if np.mean(ridge >= 11) < 0.25:
                continue
        found.append((len(rows), (x//2, y//2, right//2, bottom//2), rows//2, cols//2))
    return found


def _shaded_faces(image, surface, exposed, empty_tone, markings):
    # Textured PEI retains fine grain through a shadow. A printed matte face has
    # a smooth interior and an adjoining reflective edge absent on the bare plate.
    rgb = np.asarray(image, dtype=np.int16)
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(1.6)), dtype=np.int16)
    raw_tone = (rgb[:, :, 0] + 2*rgb[:, :, 1] + rgb[:, :, 2]) / 4
    blurred_tone = (blurred[:, :, 0] + 2*blurred[:, :, 1] + blurred[:, :, 2]) / 4
    colour = blurred[:, :, [0, 2]] - blurred[:, :, 1, None]
    colour_detail = abs(rgb[:, :, [0, 2]] - rgb[:, :, 1, None] - colour).max(axis=2)
    residual = np.clip(abs(raw_tone - blurred_tone) + 0.32*colour_detail, 0, 255).astype(np.uint8)
    grain = _half(np.asarray(Image.fromarray(residual).filter(ImageFilter.BoxBlur(3))))
    tone = _half(blurred_tone)
    grain /= np.maximum(18, _half(np.asarray(image.convert("L").filter(ImageFilter.BoxBlur(3)))))
    neutral = abs(_half(colour)).max(axis=2) < 18
    inner = _interior(surface, 3)
    textured = surface & (grain > 0.095) & (tone > 29)
    found = []
    for level in range(24, 93, 9):
        smooth = surface & neutral & (grain < 0.065) & (abs(tone - level) < 7)
        for count, box in _clusters(smooth, minimum=17):
            x, y, right, bottom = box
            width, height = right - x, bottom - y
            if not (4 <= width < 82 and 4 <= height < 58) or count < 0.23 * width * height:
                continue
            yy, xx = np.nonzero(smooth[y:bottom, x:right])
            yy, xx = yy + y, xx + x
            if np.mean(inner[yy, xx]) < 0.9 or np.mean(markings[yy, xx]) > 0.35:
                continue
            nearby = np.s_[max(0, y-6):min(180, bottom+9), max(0, x-8):min(320, right+8)]
            if textured[nearby].sum() < max(22, 0.085 * (width + 8) * (height + 8)):
                continue
            roi = np.s_[max(0, y-4):min(180, bottom+4), max(0, x-4):min(320, right+4)]
            face = smooth[roi]
            alongside = np.asarray(Image.fromarray(face.astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0
            edge = alongside & ~face & surface[roi] & (tone[roi] > max(79, level + 39))
            bright = _clusters(edge, opening=False, minimum=5)
            if not bright:
                continue
            length, (bx, by, bx1, by1) = bright[0]
            if length < 0.32 * max(width, height) or max(bx1-bx, by1-by) < 6:
                continue
            bare = exposed[nearby]
            if bare.sum() < 20:
                continue
            offset = np.median((tone[nearby] - empty_tone[nearby])[bare])
            new_edge = edge & ~exposed[roi] & (tone[roi] - empty_tone[roi] - offset >= 19)
            ey, ex = np.nonzero(new_edge[by:by1, bx:bx1])
            if len(ey) < max(5, 0.33 * length):
                continue
            yy = np.concatenate((yy, ey + roi[0].start + by))
            xx = np.concatenate((xx, ex + roi[1].start + bx))
            bounds = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
            found.append((length, bounds, yy, xx))
    return found


def _texture_detail(tone):
    smoothed = np.asarray(Image.fromarray(tone.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)))
    return tone - smoothed


def _repeat_score(detail, x, y, dx, dy):
    center = detail[y-7:y+8, x-7:x+8]
    center = center - center.mean()
    length = np.linalg.norm(center)
    if length < 45:
        return 0
    score = 1.0
    for sign in (-1, 1):
        cx, cy = x + sign*dx, y + sign*dy
        patch = detail[cy-7:cy+8, cx-7:cx+8]
        if patch.shape != center.shape:
            return 0
        patch = patch - patch.mean()
        score = min(score, float(np.sum(center*patch) / max(1, length*np.linalg.norm(patch))))
    return score


def _coating_repeats(current, empty, box):
    x, y, right, bottom = box
    cx, cy = (x+right)//2, (y+bottom)//2
    if not (32 <= cx < 288 and 32 <= cy < 148):
        return False
    for step in range(5, 19):
        for skew in range(-4, 5):
            for dx, dy in ((step, skew), (skew, step)):
                if _repeat_score(current, cx, cy, dx, dy) < 0.83:
                    continue
                # The specular bands on a woven sheet shift with bed height.
                # Require the same spacing on the measured bare coating as well.
                for sx, sy in ((cx, cy), (cx-dx, cy-dy), (cx+dx, cy+dy)):
                    for tilt in (-3, 0, 3):
                        ex, ey = (dx, dy+tilt) if dx == step else (dx+tilt, dy)
                        if _repeat_score(empty, sx, sy, ex, ey) >= 0.63:
                            return True
    return False


def _bright_faces(levels, view, inside, expected, frame):
    tone = _half(levels[:, :, 0])
    neutral = abs(_half(levels[:, :, 1:])).max(axis=2) < 22
    valid = inside & view.exposed
    if valid.sum() < 60:
        return []
    bias = np.median((tone - expected)[valid])
    near_peak = np.asarray(Image.fromarray(expected.clip(0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(11)))
    bright = inside & view.foreground & neutral & (tone >= 88) & (tone - expected - bias >= 20)
    if frame is not None:
        pattern = frame.tone
    else:
        smooth = Image.fromarray(tone.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))
        pattern = np.asarray(smooth, dtype=np.float32)
    actual_detail, reference_detail = _texture_detail(pattern), _texture_detail(expected)
    regions = []
    for count, (x, y, right, bottom) in _clusters(bright, minimum=19):
        if min(right-x, bottom-y) < 3 or count < 0.30 * (right-x) * (bottom-y):
            continue
        yy, xx = np.nonzero(bright[y:bottom, x:right])
        yy, xx = yy+y, xx+x
        if np.count_nonzero(tone[yy, xx] > near_peak[yy, xx] + bias + 14) < max(10, 0.35 * count):
            continue
        ring = np.s_[max(0, y-5):min(180, bottom+6), max(0, x-6):min(320, right+6)]
        bare = valid[ring]
        if bare.sum() < max(20, 0.12 * count):
            continue
        if np.median(tone[yy, xx]) < np.median(tone[ring][bare]) + 31:
            continue
        if _coating_repeats(actual_detail, reference_detail, (x, y, right, bottom)):
            continue
        regions.append((count, (x, y, right, bottom), yy, xx))
    return regions


def _distinct_regions(regions):
    chosen = []
    for item in sorted(regions, key=lambda group: group[0], reverse=True):
        x, y, right, bottom = item[1]
        area = (right - x) * (bottom - y)
        for _, (a, b, c, d), _, _ in chosen:
            overlap = max(0, min(c, right)-max(a, x)) * max(0, min(d, bottom)-max(b, y))
            if overlap >= 0.45 * min(area, (c-a)*(d-b)):
                break
        else:
            chosen.append(item)
            if len(chosen) == 4:
                break
    return chosen


def visible_print_material(image: Image.Image, view: BedView, reference, frame=None):
    if image.width < 480:
        return None
    rgb = _native_image(image)
    levels = _sensor_levels(rgb)
    reference_rows = _reference_rows(view, reference, 180)
    surface = view.surface_mask((320, 180))
    markings = reference.markings[reference_rows]
    inside = _interior(surface, 3)
    bare_tone = reference.frame.tone[reference_rows]
    colour = _printed_colour(levels, inside, reference.frame.chroma[reference_rows], markings)
    bright = _bright_faces(levels, view, inside & ~markings, bare_tone, frame)
    faces = _shaded_faces(rgb, surface, view.exposed, bare_tone, markings)
    if not colour and not faces and not bright:
        return None
    mapped = _reference_rows(view, reference, 360)
    bias = _native_bias(levels, view, reference, mapped)
    visible = []
    for region in colour + bright + faces:
        _, (x, y, right, bottom), yy, xx = region
        if _explained(levels, reference, mapped, bias, 2*yy, 2*xx):
            continue
        if frame is not None:
            left, top = max(0, x-6), max(0, y-6)
            area = np.s_[top:min(180, bottom+6), left:min(320, right+6)]
            reference_y = reference_rows[area[0]]
            old = np.dstack((reference.frame.tone[reference_y, area[1]], reference.frame.chroma[reference_y, area[1]]))
            now = np.dstack((frame.tone[area], frame.chroma[area]))
            actual_patch = np.zeros(old.shape[:2], dtype=bool)
            actual_patch[yy-top, xx-left] = True
            usable = surface[area]
            if _same_pattern(old[usable], now[usable], actual_patch[usable]):
                continue
        visible.append(region)
    chosen = _distinct_regions(visible)
    if not chosen:
        return None
    foreground, pigment = view.foreground.copy(), view.pigment.copy()
    colour_boxes = {item[1] for item in colour}
    matte_boxes = {item[1] for item in faces}
    boxes, matte = [], []
    measured = np.zeros_like(foreground)
    for _, box, yy, xx in chosen:
        measured[yy, xx] = True
        if box in colour_boxes:
            pigment[yy, xx] = True
        boxes.append([round(v * (image.height/180 if i % 2 else image.width/320)) for i, v in enumerate(box)])
        if box in matte_boxes:
            matte.append(boxes[-1])
    foreground |= measured
    evidence = {**view.evidence, "basis": "illuminated active camera", "signal": "local print material",
                "regions": boxes, "native_colour_regions": sum(item[1] in colour_boxes for item in chosen),
                "matte_face_regions": len(matte), "matte_boxes": matte}
    result = {"status": "candidate", "score": round(float(measured.sum()) / view.evidence["surface_pixels"], 5),
              "reason": "A visible printed surface differs locally from the calibrated empty plate", "evidence": evidence}
    return result, replace(view, evidence=evidence, foreground=foreground, pigment=pigment, exposed=view.exposed & ~measured)


def _contours(image):
    mono = image.convert("L").resize((320, 180), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(0.55))
    tone = np.asarray(mono, dtype=np.float32)
    gy, gx = np.gradient(tone)
    return tone, np.stack((gx, gy), axis=-1)


def _match_contour(old, new, center, surface):
    old_tone, old_gradient = old
    tone, gradient = new
    x, y = center
    top, bottom = max(8, y-5), min(172, y+6)
    left, right = max(6, x-7), min(314, x+8)
    if top >= bottom or left >= right:
        return None
    yy, xx = np.mgrid[top:bottom, left:right]
    magnitude = np.linalg.norm(old_gradient[yy, xx], axis=-1)
    selected = magnitude >= max(6, np.quantile(magnitude, 0.64))
    if selected.sum() < 16:
        return None
    yy, xx, magnitude = yy[selected], xx[selected], magnitude[selected]
    light = old_tone[yy, xx]
    if np.ptp(xx) < 5 or np.ptp(yy) < 4 or np.ptp(np.percentile(light, (12, 88))) < 21:
        return None
    dy, dx = np.mgrid[-5:7, -2:3]
    dy, dx = dy.ravel(), dx.ravel()
    ny, nx = yy + dy[:, None], xx + dx[:, None]
    current = gradient[ny, nx]
    length = np.linalg.norm(current, axis=-1)
    cosine = (current * old_gradient[yy, xx]).sum(axis=-1) / np.maximum(1, length * magnitude)
    matched = surface[ny, nx] & (cosine > 0.75) & (length > np.maximum(3, 0.12*magnitude))
    count = matched.sum(axis=1).clip(1)
    now = tone[ny, nx]
    a = (light - ((matched * light).sum(axis=1)/count)[:, None]) * matched
    b = (now - ((matched * now).sum(axis=1)/count)[:, None]) * matched
    correlation = (a*b).sum(axis=1) / np.maximum(1, np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
    scores = matched.mean(axis=1) * correlation
    best = int(scores.argmax())
    if scores[best] < 0.74 or (length[best]*matched[best]).sum()/count[best] < 5:
        return None
    use = matched[best]
    return float(scores[best]), (int(dx[best]), int(dy[best])), center, ny[best, use], nx[best, use]


def continuing_matte_face(image, previous_image, current: BedView, previous: BedView):
    """Re-observe separate contour patches on an earlier directly measured matte part."""
    if previous.evidence.get("signal") != "local print material" or not previous.evidence.get("matte_face_regions"):
        return None
    old, new = _contours(previous_image), _contours(image)
    surface = _interior(current.surface_mask((320, 180)), 2)
    sx, sy = 320/previous.size[0], 180/previous.size[1]
    for left, top, far, base in previous.evidence.get("matte_boxes", ()):
        x, y, right, bottom = round(left*sx), round(top*sy), round(far*sx), round(base*sy)
        if right-x < 4 or bottom-y < 4:
            continue
        matches = []
        for cy in np.linspace(y-2, bottom+2, 5).round().astype(int):
            for cx in np.linspace(x-2, right+2, 6).round().astype(int):
                result = _match_contour(old, new, (cx, cy), surface)
                if result is not None:
                    matches.append(result)
        for _, shift, center, yy, xx in sorted(matches, key=lambda group: group[0], reverse=True):
            for _, other_shift, other_center, other_y, other_x in matches:
                # Neighbouring sample windows can share one bright line. Require
                # spatially distinct edges which agree on the local bed movement.
                if max(abs(center[0]-other_center[0]), abs(center[1]-other_center[1])) < 8:
                    continue
                if max(abs(shift[0]-other_shift[0]), abs(shift[1]-other_shift[1])) > 2:
                    continue
                ys, xs = np.concatenate((yy, other_y)), np.concatenate((xx, other_x))
                measured = np.zeros_like(surface)
                measured[ys, xs] = True
                if measured.sum() < 26 or np.mean(current.exposed[ys, xs]) > 0.84:
                    continue
                box = [round(v * (image.height/180 if i % 2 else image.width/320))
                       for i, v in enumerate((xs.min(), ys.min(), xs.max()+1, ys.max()+1))]
                evidence = {**current.evidence, "basis": "illuminated active camera", "signal": "continuing matte face",
                            "regions": [box], "matched_edge_pixels": int(measured.sum())}
                answer = {"status": "candidate", "score": round(float(measured.sum()) / evidence["surface_pixels"], 5),
                          "reason": "Distinct edges of the earlier matte part remain visible through the shadow",
                          "evidence": evidence}
                return answer, replace(current, evidence=evidence, foreground=current.foreground | measured,
                                       exposed=current.exposed & ~measured)
    return None
