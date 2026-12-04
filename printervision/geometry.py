"""Masks in analysis pixels derived from a registered camera view."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def polygon_mask(points, source_size: tuple[int, int], size: tuple[int, int]) -> np.ndarray | None:
    if points is None or len(points) < 3:
        return None
    sx, sy = size[0] / source_size[0], size[1] / source_size[1]
    polygon = [(round(x * sx), round(y * sy)) for x, y in points]
    image = Image.new("1", size)
    ImageDraw.Draw(image).polygon(polygon, fill=1)
    return np.asarray(image)


@dataclass(frozen=True)
class BedView:
    """Optical support for a frame. The arrays live only in the short comparison history."""
    size: tuple[int, int]
    evidence: dict
    foreground: np.ndarray
    pigment: np.ndarray
    chroma: np.ndarray
    exposed: np.ndarray

    def surface_mask(self, size: tuple[int, int]) -> np.ndarray:
        return polygon_mask(self.evidence["polygon"], self.size, size)

    def material_mask(self, size: tuple[int, int]) -> np.ndarray:
        if self.foreground.shape == (size[1], size[0]):
            return self.foreground
        image = Image.fromarray(self.foreground)
        return np.asarray(image.resize(size, Image.Resampling.NEAREST))


def _clusters(mask: np.ndarray, *, opening: bool = True, minimum: int = 12) -> list[tuple[int, tuple[int, int, int, int]]]:
    # Opening removes isolated JPEG noise while keeping narrow printed strips.
    grid = mask.astype(np.uint8)
    if opening:
        filtered = Image.fromarray(grid).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
        grid = np.asarray(filtered).copy()
    height, width = grid.shape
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
        if count >= minimum:
            components.append((count, (x0, y0, x1 + 1, y1 + 1)))
    return sorted(components, reverse=True)
