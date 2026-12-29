"""Read a scan along a surface. Works with OME-Zarr scans and with the .vcd3d.zarr scans of December 2026."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import ndimage
from vesuvius.ink_detection.volume_io import open_volume_root, select_volume_level

from .surface import GRID, normals

TILE = 128
ATTEMPTS = 8


def open_scan(source: str, level: str = "0", cache: Path = Path("scan_cache")):
    return select_volume_level(open_volume_root(source, cache_dir=cache), level, source=source)


def flatten(volume, points: np.ndarray, depths: np.ndarray, quiet: bool = False) -> np.ndarray:
    """The scan [depth, row, col] at the given voxels along the normal. One pixel is one voxel; 0 where there is no surface."""
    shape, normal_map = tuple(GRID * n for n in points.shape[:2]), normals(points)
    result = np.zeros((len(depths), *shape), np.uint8)

    def sample(y: int, x: int) -> tuple[int, int, np.ndarray]:
        rows, cols = min(TILE, shape[0] - y), min(TILE, shape[1] - x)
        grid = np.meshgrid((y + np.arange(rows, dtype=np.float32)) / GRID, (x + np.arange(cols, dtype=np.float32)) / GRID, indexing="ij")
        centre, normal = (np.stack([ndimage.map_coordinates(a[..., k], grid, order=1, cval=np.nan) for k in range(3)]) for a in (points, normal_map))
        position = centre[:, None] + normal[:, None] * depths[None, :, None, None]
        good, out = ~np.isnan(position).any(axis=(0, 1)), np.zeros((len(depths), rows, cols), np.uint8)
        if not good.any():
            return y, x, out
        low = np.maximum(np.floor(position[:, :, good].min(axis=(1, 2))).astype(int) - 1, 0)
        high = np.minimum(np.ceil(position[:, :, good].max(axis=(1, 2))).astype(int) + 2, volume.shape)
        if (high <= low).any():
            return y, x, out
        for attempt in range(ATTEMPTS):
            try:
                box = np.asarray(volume[low[0] : high[0], low[1] : high[1], low[2] : high[2]])
                break
            except RuntimeError:  # the reader reports network trouble this way
                if attempt == ATTEMPTS - 1:
                    raise
                time.sleep(min(30, 2**attempt))
        local = np.where(np.isnan(position), -10, position - low[:, None, None, None])
        return y, x, ndimage.map_coordinates(box, local, order=1, cval=0, output=np.float32).round().astype(np.uint8)

    tiles, begin = [(y, x) for y in range(0, shape[0], TILE) for x in range(0, shape[1], TILE)], time.time()
    with ThreadPoolExecutor(6) as pool:
        for count, job in enumerate(as_completed([pool.submit(sample, *tile) for tile in tiles]), 1):
            y, x, tile = job.result()
            result[:, y : y + tile.shape[1], x : x + tile.shape[2]] = tile
            if not quiet and (count % 100 == 0 or count == len(tiles)):
                print(f"  {count} of {len(tiles)} tiles, {time.time() - begin:.0f} s", flush=True)
    return result
