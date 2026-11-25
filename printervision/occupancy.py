"""CPU-only foreground model calibrated on verified empty CC2 build plates."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


SIZE = (320, 180)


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
    cols: np.ndarray
    sampled_rows: np.ndarray
    sampled_cols: np.ndarray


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


def _reference(path: Path, item: dict) -> Reference:
    with Image.open(path / item["file"]) as image:
        width, height = image.size
        points = [(round(x * SIZE[0] / width), round(y * SIZE[1] / height)) for x, y in item["polygon"]]
        frame = _frame(image)
    mask = Image.new("L", SIZE)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    rows, cols = np.nonzero(np.asarray(mask))
    sampled = (rows % 3 == 0) & (cols % 4 == 0)
    if sampled.sum() < 120:
        raise ValueError(f"Reference region is too small: {item['file']}")
    return Reference(item["file"], frame, rows, cols, rows[sampled], cols[sampled])


def _shifted(rows: np.ndarray, shift: int) -> tuple[np.ndarray, np.ndarray]:
    projected = rows + shift
    return projected, (projected >= 0) & (projected < SIZE[1])


def _align(frame: Frame, reference: Reference) -> tuple[float, int]:
    rows, cols = reference.sampled_rows, reference.sampled_cols
    best: tuple[float, int] = (float("inf"), 0)
    shifts = range(-13, 32)
    anchored = frame.mark is not None and reference.frame.mark is not None
    if frame.mark is not None and not anchored:
        return best
    if anchored:
        predicted = round(frame.mark - reference.frame.mark)
        shifts = range(max(-13, predicted - 4), min(32, predicted + 5))
    for shift in shifts:
        moved, visible = _shifted(rows, shift)
        if visible.mean() < 0.72:
            continue
        rr, yy, xx = rows[visible], moved[visible], cols[visible]
        expected, actual = reference.frame.tone[rr, xx], frame.tone[yy, xx]
        exposure = np.median(actual - expected)
        if abs(exposure) > 55:
            continue
        tone_error = np.abs(actual - expected - exposure)
        colors = frame.chroma[yy, xx] - reference.frame.chroma[rr, xx]
        chroma_error = np.abs(colors - np.median(colors, axis=0)).max(axis=1)
        errors = tone_error + chroma_error * 0.25
        # A partly occupied plate may still align using its visible background.
        shift_error = abs(shift - predicted) * 0.5 if anchored else abs(shift) * 0.075
        cost = float(np.median(errors) + np.quantile(errors, 0.73) * 0.24 + shift_error)
        if cost < best[0]:
            best = (cost, shift)
    return best


def _clusters(mask: np.ndarray) -> list[tuple[int, tuple[int, int, int, int]]]:
    # This opening removes isolated JPEG noise while keeping narrow printed strips.
    filtered = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    grid = np.asarray(filtered).copy()
    width, height = SIZE
    components = []
    for sy, sx in zip(*np.nonzero(grid)):
        if not grid[sy, sx]:
            continue
        sy, sx = int(sy), int(sx)
        pending = [(sy, sx)]
        grid[sy, sx] = 0
        count, x0, y0, x1, y1 = 0, sx, sy, sx, sy
        while pending:
            y, x = pending.pop()
            count += 1
            x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < height and 0 <= xx < width and grid[yy, xx]:
                    grid[yy, xx] = 0
                    pending.append((yy, xx))
        if count >= 12:
            components.append((count, (x0, y0, x1 + 1, y1 + 1)))
    return sorted(components, reverse=True)


class BedModel:
    """Robust plate registration followed by thresholded contiguous foreground residuals."""

    def __init__(self, calibration_dir: Path):
        self.calibration_dir = Path(calibration_dir)
        items = json.loads((self.calibration_dir / "refs.json").read_text(encoding="utf-8-sig"))
        self.references = [_reference(self.calibration_dir, item) for item in items]
        if not self.references:
            raise ValueError("No verified empty plate references")
        # Defaults are fixed for the trial. Predicted labels never retrain the reference model.
        self.threshold = 0.020
        settings = self.calibration_dir / "model.json"
        if settings.exists():
            self.threshold = float(json.loads(settings.read_text(encoding="utf-8-sig")).get("threshold", self.threshold))

    def predict(self, image: Image.Image) -> dict:
        if abs(image.width / image.height - 16 / 9) > 0.05:
            return {"status": "unavailable", "score": None, "reason": "Unexpected camera aspect ratio"}
        frame = _frame(image)
        if float(np.quantile(frame.tone, 0.85)) < 24:
            return {"status": "unavailable", "score": None, "reason": "The frame is too dark"}
        candidates = [(_align(frame, ref), ref) for ref in self.references]
        (cost, shift), reference = min(candidates, key=lambda candidate: candidate[0][0])
        # With the plate marking located, changing head shadows need not invalidate the pose.
        fit_limit = 30 if frame.mark is not None and reference.frame.mark is not None else 24
        if cost > fit_limit:
            return {"status": "unavailable", "score": None, "reason": "The bed does not match a calibrated view",
                    "evidence": {"fit": round(cost, 2) if np.isfinite(cost) else None}}

        rows, cols = reference.rows, reference.cols
        moved, visible = _shifted(rows, shift)
        rr, yy, xx = rows[visible], moved[visible], cols[visible]
        actual = frame.tone[yy, xx]
        expected = reference.frame.tone[rr, xx]
        if np.quantile(actual, 0.7) < 22 or np.median(actual) < max(12, np.median(expected) * 0.27):
            return {"status": "unavailable", "score": None, "reason": "The bed is too dark"}
        signed = actual - expected
        tone = abs(signed - np.median(signed))
        colors = frame.chroma[yy, xx] - reference.frame.chroma[rr, xx]
        chroma = np.abs(colors - np.median(colors, axis=0)).max(axis=1)
        limit = max(14.0, 3.6 * float(np.median(tone)))
        mask = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
        mask[yy, xx] = (tone > limit) | ((chroma > 13) & (tone > 5))
        blobs = _clusters(mask)
        largest = blobs[0][0] if blobs else 0
        second = blobs[1][0] if len(blobs) > 1 else 0
        score = (largest + second * 0.45) / len(rr)
        present = score >= self.threshold
        scale_x, scale_y = image.width / SIZE[0], image.height / SIZE[1]
        return {"status": "candidate" if present else "clear", "score": round(score, 5),
                "reason": "A connected region differs from the empty bed" if present else "The visible area resembles an empty bed",
                "evidence": {"reference": reference.name, "fit": round(cost, 2), "shift_px": round(shift * scale_y),
                             "coverage": round(float(visible.mean()), 3), "threshold": self.threshold,
                             "regions": [[round(x0 * scale_x), round(y0 * scale_y), round(x1 * scale_x), round(y1 * scale_y)]
                                         for _, (x0, y0, x1, y1) in blobs[:4]]}}
