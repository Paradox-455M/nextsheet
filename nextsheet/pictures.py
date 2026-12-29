"""Pictures to check a result by eye."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .surface import GRID


def grey(data: np.ndarray) -> np.ndarray:
    return np.clip((data.astype(np.float32) - 30) * 1.5, 0, 255).astype(np.uint8)


def cuts(stack: np.ndarray, depth: np.ndarray, sure: np.ndarray, before: int, limit: float, path: Path, count: int = 6, other: np.ndarray | None = None) -> None:
    """The scan cut across the sheets. Blue: where we started. Orange: the side we found. Red: where it is a guess. Green: ``other``."""
    rows = np.linspace(0, len(depth) - 1, count + 2).astype(int)[1:-1]
    tall, wide = 3 * len(stack), min(stack.shape[2] // 2, 1800)
    sheet = Image.new("RGB", (wide, count * (tall + 20)), "white")
    for place, row in enumerate(rows):
        y, top = row * GRID, place * (tall + 20)
        cut = grey(stack[:, max(y - 2, 0) : y + 3, : 2 * wide].astype(np.float32).mean(1))
        image = Image.fromarray(cut).resize((wide, tall)).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.line((0, 3 * before, wide, 3 * before), fill=(80, 160, 255))
        for values, colour in ((other, (60, 220, 60)), (depth, (255, 140, 0))):
            if values is None:
                continue
            for k in range(min(depth.shape[1] - 1, 2 * wide // GRID)):
                a, b = float(values[row, k]), float(values[row, k + 1])
                if np.isfinite(a) and np.isfinite(b):
                    guess = values is depth and sure[row, k] < limit
                    draw.line((k * GRID // 2, 3 * (before + a), (k + 1) * GRID // 2, 3 * (before + b)), fill=(255, 40, 40) if guess else colour, width=2)
        ImageDraw.Draw(sheet).text((4, top + 4), f"row {y}", fill="black")
        sheet.paste(image, (0, top + 18))
    sheet.save(path)
