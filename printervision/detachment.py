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


def _point_box(points: np.ndarray) -> tuple[int, int, int, int]:
    y, x = points.T
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def _texture_anchors(image, previous, shared_plate, shift):
    """Verify a doubtful rim alignment on independently measured patches of bare PEI."""
    def grain(frame):
        mono = frame.convert("L").resize(SIZE, Image.Resampling.BOX)
        return np.asarray(mono, dtype=np.float32) - np.asarray(mono.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)

    before, after = grain(previous), grain(image)
    dx, dy = shift
    anchors = []
    for top in range(8, SIZE[1] - 8, 24):
        for left in range(6, SIZE[0] - 6, 40):
            tile = shared_plate[top:min(top + 24, SIZE[1] - 8), left:min(left + 40, SIZE[0] - 6)]
            y, x = np.nonzero(tile)
            if len(y) < 120:
                continue
            y, x = y[::2] + top, x[::2] + left
            target = after[y, x]
            target = target - target.mean()
            offsets = ((0, 0), (0, 2), (0, -2), (2, 0), (-2, 0))
            samples = np.stack([before[y - dy + sy, x - dx + sx] for sx, sy in offsets])
            samples -= samples.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(samples, axis=1) * np.linalg.norm(target)
            if norms[0] < 8 * len(y):
                continue
            correlations = (samples @ target) / np.maximum(norms, 1)
            if correlations[0] >= 0.60 and correlations[0] - correlations[1:].max() >= 0.16:
                anchors.append((round(x.mean()), round(y.mean())))
    if len(anchors) < 6:
        return None
    points = np.asarray(anchors)
    if np.ptp(points[:, 0]) < 72 or np.ptp(points[:, 1]) < 26:
        return None
    return points


def _bare_surround(old_bare, new_bare, residual, box) -> bool:
    """Require measured, stationary plate beside the footprint on multiple sides."""
    x0, y0, x1, y1 = box
    margin = 12
    left, right = max(0, x0 - margin), min(SIZE[0], x1 + margin)
    top, bottom = max(0, y0 - margin), min(SIZE[1], y1 + margin)
    sides = (np.s_[top:max(top, y0 - 2), left:right], np.s_[min(bottom, y1 + 2):bottom, left:right],
             np.s_[y0:y1, left:max(left, x0 - 2)], np.s_[y0:y1, min(right, x1 + 2):right])
    supports = 0
    for side in sides:
        known = old_bare[side]
        stable = known & new_bare[side] & (residual[side] < 14)
        if stable.sum() >= max(12, 0.30 * known.size, 0.65 * known.sum()):
            supports += 1
    return supports >= 3


def _motion_explains_edge(points, prior_locations, aligned, new, residual, offset) -> bool:
    """The actual edge pixels must agree better after the proposed rigid motion."""
    oy, ox = prior_locations.T
    valid = (oy >= 0) & (oy < SIZE[1]) & (ox >= 0) & (ox < SIZE[0])
    if valid.sum() < 8:
        return False
    rows, cols = points[valid].T
    moved = np.linalg.norm(new[rows, cols] - aligned[oy[valid], ox[valid]] - offset, axis=1)
    stationary = float(np.median(residual[rows, cols]))
    return stationary >= 14 and np.median(moved) < 0.62 * stationary


def _orientation(points):
    """Second and fourth angular moments give axes for elongated and square footprints."""
    y, x = (points - points.mean(axis=0)).T
    z = y + 1j * x
    radius = abs(z)
    for order, minimum in ((2, 0.43), (4, 0.13)):
        moment = np.sum(z ** order) / np.sum(radius ** order)
        if abs(moment) >= minimum:
            return np.angle(moment) / order, order
    return None


def _rigid_match(source, target, target_id, labels, old_pigment, old_bare, new_bare,
                 aligned, new, residual, offset):
    origin, destination = source.mean(axis=0), target.mean(axis=0)
    delta = np.rint(destination - origin).astype(int)
    distance = np.linalg.norm(delta)
    if distance > 90:
        return None
    y, x = source.T
    yy, xx = target.T
    left = labels[y, x] != target_id
    arrived = ~old_pigment[yy, xx]
    if min(left.sum(), arrived.sum()) < 8:
        return None
    # A translated contour can overlap its previous position almost entirely.
    # Distinct axes or corners also give an independently measurable orientation.
    angles = [0.0] if distance >= 3 else []
    old_axis, new_axis = _orientation(source), _orientation(target)
    period = None
    if old_axis and new_axis and old_axis[1] == new_axis[1]:
        period = math.tau / old_axis[1]
        angle = (new_axis[0] - old_axis[0] + period / 2) % period - period / 2
        if abs(angle) >= math.radians(9):
            equivalent = [(angle + k * period + math.pi) % math.tau - math.pi for k in range(old_axis[1])]
            angles.extend(sorted(equivalent, key=abs))
    if not angles:
        return None
    bounds = _point_box(np.concatenate((source, target)))
    source_min = source.min(axis=0)
    source_mask = np.zeros(source.max(axis=0) - source_min + 1, dtype=bool)
    source_mask[tuple((source - source_min).T)] = True
    for angle in angles:
        rotation = np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))
        if angle:
            forward = np.rint((source - origin) @ rotation.T + destination).astype(int)
            prior_source = np.rint((source[left] - destination) @ rotation + origin).astype(int)
            reverse = np.rint((target - destination) @ rotation + origin).astype(int)
            prior_target = reverse[arrived]
        else:
            forward = source + delta
            prior_source, prior_target = source[left] - delta, target[arrived] - delta
        ty, tx = forward.T
        valid = (ty >= 0) & (ty < SIZE[1]) & (tx >= 0) & (tx < SIZE[0])
        hits = np.count_nonzero(labels[ty[valid], tx[valid]] == target_id)
        total = len(source) + len(target)
        score = 2 * hits / total
        if angle:
            # Compare both directions. Rounding a rotated pixel grid is not one-to-one.
            inner = reverse - source_min
            valid = ((inner >= 0) & (inner < source_mask.shape)).all(axis=1)
            reverse_hits = np.count_nonzero(source_mask[tuple(inner[valid].T)])
            score = min(hits / len(source), reverse_hits / len(target))
        if score < 0.86 or score - 2 * np.count_nonzero(~left) / total < 0.06:
            continue
        if not (_motion_explains_edge(source[left], prior_source, aligned, new, residual, offset)
                and _motion_explains_edge(target[arrived], prior_target, aligned, new, residual, offset)):
            continue
        old_edge = np.count_nonzero(new_bare[y[left], x[left]])
        new_edge = np.count_nonzero(old_bare[yy[arrived], xx[arrived]])
        confirmed = (old_edge >= max(2, 0.05 * left.sum()) and new_edge >= max(2, 0.05 * arrived.sum())
                     and _bare_surround(old_bare, new_bare, residual, bounds))
        return confirmed, score, delta, angle, period
    return None


def _compare_pigment(aligned, new, old_pigment, new_pigment, old_bare, new_bare, old_material,
                     new_material, residual, offset, pixels, geometry, candidate):
    """Track measured coloured silhouettes relative to the surrounding bare plate."""
    sources = _components(old_pigment)
    if not sources:
        return None
    destinations = _components(new_pigment)
    labels = np.zeros(old_pigment.shape, dtype=np.int32)
    for i, points in enumerate(destinations, 1):
        labels[tuple(points.T)] = i

    color_error = np.linalg.norm(new[:, :, 1:] - aligned[:, :, 1:] - offset[1:], axis=-1)
    retained = new_pigment & (color_error <= 17)
    all_retained = True
    unseen = None
    for source in sources:
        y, x = source.T
        count = len(source)
        retention = float(np.mean(retained[y, x]))
        if retention >= 0.90 and np.count_nonzero(new_bare[y, x]) < 0.04 * count:
            continue
        all_retained = False
        box = _point_box(source)
        if retention < 0.40:
            unseen = box
        source_color = np.median(aligned[y, x, 1:], axis=0) + offset[1:]
        for i, destination in enumerate(destinations, 1):
            if not 0.78 * count <= len(destination) <= 1.28 * count:
                continue
            yy, xx = destination.T
            if np.linalg.norm(source_color - np.median(new[yy, xx, 1:], axis=0)) > 14:
                continue
            match = _rigid_match(source, destination, i, labels, old_pigment, old_bare, new_bare,
                                 aligned, new, residual, offset)
            if match is None:
                continue
            unseen = box
            confirmed, score, (dy, dx), angle, period = match
            if confirmed:
                rotation = {"rotation_degrees": round(math.degrees(angle), 1)}
                if angle:
                    rotation["contour_symmetry_degrees"] = round(math.degrees(period))
                return candidate("A coloured footprint moved relative to the surrounding plate", score, box,
                                 to_box=pixels(_point_box(destination)), footprint_shift_px=pixels((dx, dy)),
                                 **rotation)
        # A near-total colour loss alone can also be an occlusion. Require exposed plate
        # across the original footprint and stable background around it before flagging it.
        released = int(np.count_nonzero(new_bare[y, x] & (residual[y, x] > 16)))
        if (retention < 0.10 and released >= max(35, 0.58 * count)
                and _bare_surround(old_bare, new_bare, residual, box)):
            return candidate("A coloured footprint disappeared against the measured bare plate",
                             released / count, box, returned_pixels=released, previous_pixels=count)
    if unseen:
        return _result("unavailable", "The earlier coloured footprint cannot be verified in the later view",
                       from_box=pixels(unseen), **geometry)
    if all_retained:
        # A surviving coloured part cannot vouch for a separate, obscured neutral part.
        supported = (old_pigment & retained) | (new_material & (residual <= 16))
        for region in _components(old_material):
            if np.mean(supported[tuple(region.T)]) < 0.85:
                return None
        if _components(old_material & ~supported):
            return None
        return _result("clear", "Earlier visible footprints persist at their registered plate positions", 0.0,
                       checked_coloured_footprints=len(sources), **geometry)
    return None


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
    carriage_reason = None
    if optical_change > 0.29:
        carriage_reason = "The optical toolhead view changed"
    elif xy > 40 and optical_change > 0.10:
        carriage_reason = "Different head poses lack optical agreement"
    if carriage_reason and bed_views is None:
        return _result("unavailable", carriage_reason, xy_mm=round(xy, 2))

    aligned, shift, cost = _align(old, new, bed)
    check_texture = cost > 14
    if check_texture and (not math.isfinite(cost) or bed_views is None
                          or old_view.evidence.get("reference") != current_view.evidence.get("reference")):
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
    anchors = None
    if check_texture:
        if has_shared_background:
            anchors = _texture_anchors(image, previous, shared_background, shift)
        if anchors is None:
            return _result("unavailable", "The bed could not be aligned", alignment_error=round(cost, 2))
        geometry["texture_anchors"] = len(anchors)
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

    def pixels(box: tuple) -> list[int]:
        return [round(v * (image.width / SIZE[0] if i % 2 == 0 else image.height / SIZE[1]))
                 for i, v in enumerate(box)]

    contested = None
    if material is not None and max(map(abs, shift)) >= 2:
        # A change in the front rim can suggest a bed shift that never happened beside
        # the object. Compare its original camera coordinates as a second alignment.
        original_match = np.linalg.norm(new - old - offset, axis=-1) < 14
        still_at_origin = old_view.material_mask(SIZE) & material[1] & original_match
        returned = old_material & current_view.exposed & changed & bed
        contested = returned, returned & np.roll(still_at_origin, (dy, dx), axis=(0, 1))

    def candidate(reason, score, box, **evidence):
        context = dict(from_box=pixels(box), alignment=list(shift), **geometry)
        if contested is not None:
            x0, y0, x1, y1 = box
            area = np.s_[y0:y1, x0:x1]
            if contested[1][area].sum() >= max(18, 0.75 * contested[0][area].sum()):
                return _result("unavailable", "The local footprint disagrees with the plate alignment", **context)
        if anchors is not None:
            x0, y0, x1, y1 = box
            local = ((anchors[:, 0] >= x0 - 40) & (anchors[:, 0] <= x1 + 40)
                     & (anchors[:, 1] >= y0 - 24) & (anchors[:, 1] <= y1 + 24))
            if local.sum() < 2:
                return _result("unavailable", "Too few matching plate patches near the apparent motion", **context)
        return _result("candidate", reason, round(score, 3), **context, **evidence)

    pigment_check = None
    if (has_shared_background and current_view.evidence.get("reference")
            and old_view.evidence.get("reference") == current_view.evidence["reference"]):
        old_pigment = np.roll(old_view.pigment, (dy, dx), axis=(0, 1))
        pigment_check = _compare_pigment(
            aligned, new, old_pigment & bed, current_view.pigment & bed, old_exposed & bed,
            current_view.exposed & bed, old_material & bed, material[1] & bed, residual, offset,
            pixels, {**geometry, "alignment": list(shift)}, candidate)
        if pigment_check and pigment_check["status"] == "candidate":
            return pigment_check
    if check_texture:
        return _result("unavailable", "Plate texture supports only a localized motion check in this view",
                       alignment_error=round(cost, 2), **geometry)
    if carriage_reason:
        if pigment_check and not widespread:
            return pigment_check
        return _result("unavailable", carriage_reason, xy_mm=round(xy, 2))
    lost, gained = _regions(aligned, new, bed, changed, material)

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
                return candidate("Similar foreground disappeared and reappeared elsewhere", score, source.box,
                                 to_box=pixels(destination.box))
    if has_shared_background:
        for box, returned, original in _exposed_footprints(old_material, current_view.exposed, changed, bed):
            if carriage_crossed(box) or (xy > 20 and optical_change > 0.07):
                uncertain = _result("unavailable", "Carriage motion obscures the earlier material", from_box=pixels(box))
                continue
            return candidate("The calibrated bare plate is visible where material was present", returned / original,
                             box, returned_pixels=returned, previous_pixels=original)
    if lost:
        source = max(lost, key=lambda region: region.count)
        x0, y0, x1, y1 = source.box
        if source.count >= 90 and source.contrast >= 32 and min(x1 - x0, y1 - y0) >= 7:
            if (xy > 20 and (bed_views is None or optical_change > 0.07)) or optical_change > 0.18 or carriage_crossed(source.box):
                return _result("unavailable", "A single disappearing region needs a more stable toolhead view",
                               from_box=pixels(source.box), alignment=list(shift))
            score = min(0.86, 0.56 + source.count / 1600 + (source.contrast - 32) / 230)
            return candidate("A foreground region disappeared from its previous position", score, source.box)
    if uncertain is not None:
        return uncertain
    if widespread:
        return _result("unavailable", "Widespread change without a localized disappearance")
    if pigment_check and pigment_check["status"] == "unavailable":
        return pigment_check
    return _result("clear", "No stable foreground disappearance was detected", 0.0, alignment=list(shift), **geometry)
