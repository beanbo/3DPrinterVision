"""Masks in analysis pixels derived from a registered camera view."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw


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
