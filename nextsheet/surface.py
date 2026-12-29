"""tifxyz surfaces: load, resample, normals, save."""
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

GRID = 4  # voxels between two points of the surfaces this tool works on


def load(folder: Path) -> tuple[np.ndarray, float]:
    """Points [row, col, zyx] in voxels, NaN where the surface is missing, and the voxels between two points."""
    z, y, x = (np.squeeze(tifffile.imread(Path(folder) / f"{axis}.tif")).astype(np.float32) for axis in "zyx")
    points = np.stack([z, y, x], axis=-1)
    points[(points <= 0).any(-1)] = np.nan
    meta = Path(folder) / "meta.json"
    scale = json.loads(meta.read_text()).get("scale") if meta.exists() else None
    if scale:
        return points, 1 / float(scale[0])
    return points, float(np.nanmedian(np.linalg.norm(np.diff(points, axis=1), axis=-1)))


def resample(points: np.ndarray, spacing: float) -> np.ndarray:
    """The same surface with one point every GRID voxels."""
    if abs(spacing - GRID) < 0.01:
        return points
    shape = [int((n - 1) * spacing / GRID) + 1 for n in points.shape[:2]]
    at = np.stack(np.meshgrid(*(np.arange(n, dtype=np.float32) * GRID / spacing for n in shape), indexing="ij"))
    return np.stack([ndimage.map_coordinates(points[..., k], at, order=1, cval=np.nan) for k in range(3)], axis=-1)


def normals(points: np.ndarray) -> np.ndarray:
    """Unit normals of a lightly smoothed surface, so tracing jitter does not tilt the depth direction."""
    known = ~np.isnan(points[..., 0])
    weight = ndimage.gaussian_filter(known.astype(np.float32), 2)
    smooth = np.stack([ndimage.gaussian_filter(np.where(known, points[..., k], 0), 2) / np.maximum(weight, 1e-3) for k in range(3)], axis=-1)
    normal = np.cross(np.gradient(smooth, axis=0), np.gradient(smooth, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    normal[~known] = np.nan
    return normal


def points_away(points: np.ndarray, centre: tuple[float, float]) -> bool:
    """Whether the normals point away from the middle of the scroll (y, x)."""
    out = points[..., 1:] - np.asarray(centre, np.float32)
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    lean = float(np.nanmedian((normals(points)[..., 1:] * out).sum(-1)))
    if abs(lean) < 0.2:
        raise SystemExit("It is not clear which side of this surface faces the middle of the scroll. Pass --centre Y X.")
    return lean > 0


def save(folder: Path, points: np.ndarray, **notes) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    missing = np.isnan(points).any(-1)
    for k, axis in enumerate("zyx"):
        tifffile.imwrite(folder / f"{axis}.tif", np.where(missing, -1, points[..., k]).astype(np.float32))
    low, high = (f(points.reshape(-1, 3), axis=0)[::-1].tolist() for f in (np.nanmin, np.nanmax))
    meta = {"format": "tifxyz", "type": "seg", "uuid": folder.name, "scale": [1 / GRID, 1 / GRID], "bbox": [low, high], **notes}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
