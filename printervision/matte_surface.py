"""Detect visible loss of sheet texture across the edges of a broad matte print."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageFilter


def half_resolution(values):
    return values.reshape(180, 2, 320, 2, *values.shape[2:]).mean(axis=(1, 3))


def surface_texture(image):
    """Measure native grain relative to local light, including grain under a shadow."""
    rgb = np.asarray(image, dtype=np.int16)
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(1.6)), dtype=np.int16)
    raw_tone = (rgb[:, :, 0] + 2*rgb[:, :, 1] + rgb[:, :, 2]) / 4
    blurred_tone = (blurred[:, :, 0] + 2*blurred[:, :, 1] + blurred[:, :, 2]) / 4
    colour = blurred[:, :, [0, 2]] - blurred[:, :, 1, None]
    colour_detail = abs(rgb[:, :, [0, 2]] - rgb[:, :, 1, None] - colour).max(axis=2)
    residual = np.clip(abs(raw_tone - blurred_tone) + 0.32*colour_detail, 0, 255).astype(np.uint8)
    grain = half_resolution(np.asarray(Image.fromarray(residual).filter(ImageFilter.BoxBlur(3))))
    grain /= np.maximum(18, half_resolution(np.asarray(image.convert("L").filter(ImageFilter.BoxBlur(3)))))
    return half_resolution(blurred_tone), half_resolution(colour), grain


def _average(values):
    integral = np.pad(np.pad(values, 2, mode="edge"), ((1, 0), (1, 0))).cumsum(0, dtype=np.float64).cumsum(1)
    return (integral[5:, 5:] + integral[:-5, :-5] - integral[5:, :-5] - integral[:-5, 5:]) / 25


def reference_grain(image):
    return _average(surface_texture(image)[2]).astype(np.float32)


def _grain_on_bare_sheet(references, row, x, right, exterior, interior):
    # A clean sheet can be naturally smooth at the back. Compare the same
    # interior-to-flank ratio on the measured bare surfaces at this depth.
    ratios, expected = [], []
    for ref in references:
        for offset in (-6, 0, 6):
            y = int(np.clip(row+offset, 0, 179))
            if ref.mask[y, x-9:right+9].mean() < 0.90:
                continue
            grain = ref.surface_grain[y]
            flanks = np.r_[grain[x-15:x-2], grain[right+2:right+15]]
            surrounding = np.median(flanks)
            if surrounding < 0.025 or not 0.42 < surrounding/exterior < 2.2:
                continue
            central = np.median(grain[x+5:right-4])
            expected.append(central)
            ratios.append(central/surrounding)
    if not expected:
        return False
    central = np.median(expected)
    return central >= 0.036 and interior <= 0.55*central and interior/exterior <= 0.53*np.median(ratios)


def _span(grain, tone, chroma, available, references, y):
    positions = np.arange(18, 302)
    textures = np.median(sliding_window_view(grain, 7), axis=1)
    lights = np.median(sliding_window_view(tone, 7), axis=1)
    left, right = textures[positions-8], textures[positions+2]
    before, after = lights[positions-8], lights[positions+2]
    lit = np.minimum(before, after) > 26
    start = lit & (left > 0.067) & (right < 0.047) & (left-right > 0.038) & (right < 0.48*left) & (after > 0.65*before)
    end = lit & (right > 0.067) & (left < 0.047) & (right-left > 0.038) & (left < 0.48*right) & (before > 0.65*after)
    starts = positions[start & (textures[positions-15] > 0.052) & available[positions-15] & available[positions+6]]
    ends = positions[end & (textures[positions+8] > 0.052) & available[positions+14] & available[positions-6]]
    widths = ends[None, :] - starts[:, None]
    i, j = np.nonzero((widths >= 30) & (widths <= 255))
    # Rank pairs, then verify both sides together. The strongest single edge
    # can be one grain-width away from the actual boundary in a coarse coating.
    strength = np.minimum((left-right)[starts[i]-18], (right-left)[ends[j]-18])
    for k in np.argsort(-strength, kind="stable"):
        x, far = starts[i[k]], ends[j[k]]
        if available[x-9:far+9].mean() < 0.98:
            continue
        step = max(abs(lights[x+2]-lights[x-8]), abs(lights[far-8]-lights[far+2]))
        if step < 15:
            continue
        inner = grain[x+5:far-4]
        flank = np.median(np.r_[grain[x-15:x-2], grain[far+2:far+15]])
        median = np.median(inner)
        if (np.mean(inner < min(0.055, 0.60*flank)) < 0.79 or median > min(0.036, 0.4*flank)
                or np.median(tone[x+5:far-4]) < 38 or np.median(abs(chroma[x+5:far-4]).max(axis=1)) > 23):
            continue
        if _grain_on_bare_sheet(references, y, x, far, flank, median):
            return y, int(x), int(far)
    return None


def broad_matte_region(image, matches):
    """Follow both material boundaries across independently measured strips of plate."""
    if image.width < 480 or not matches:
        return None
    best = min(m.side_error for m in matches)
    refs = [m.reference for m in matches if m.side_error <= best+7 and m.reference.inspection_pose is None]
    if not refs:
        return None
    allowed = np.logical_or.reduce([ref.mask for ref in refs])
    allowed = np.asarray(Image.fromarray(allowed.astype(np.uint8)).filter(ImageFilter.MinFilter(5)), dtype=bool)
    image = image.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR)
    tone, chroma, raw = surface_texture(image)
    grain, light = _average(raw), _average(tone)
    paths, best_path = [], []
    for y in range(83, 178, 3):
        paths = [p for p in paths if y-p[-1][0] <= 6]
        row = _span(grain[y], light[y], chroma[y], allowed[y], refs, y)
        if row is None:
            continue
        _, x, far = row
        nearby = [p for p in paths if max(abs(x-p[-1][1]), abs(far-p[-1][2])) <= 3*(y-p[-1][0])+3]
        path = max(nearby, key=len, default=[]) + [row]
        paths.append(path)
        if len(path) > len(best_path):
            best_path = path
    if len(best_path) < 4 or best_path[-1][0]-best_path[0][0] < 9:
        return None
    top, bottom = best_path[0][0]-1, best_path[-1][0]+2
    left, right = min(p[1] for p in best_path)+2, max(p[2] for p in best_path)-1
    count = sum(int(np.count_nonzero(grain[y-1:y+2, lo+2:hi-1] < 0.055)) for y, lo, hi in best_path)
    if count < max(450, 0.40*(bottom-top)*(right-left)):
        return None
    return count, (left, top, right, bottom), len(best_path), [r.name for r in refs]
