"""Find the written side of the next sheet in a flattened stack of layers, from the scan alone.

A scroll is rolled with the writing inside, so going towards the middle the written side of a sheet is where papyrus ends and
air begins, and going outwards it is where air ends and papyrus begins. Three clues are put together:

  edge       how clear such a step in brightness is, at every place and depth
  direction  which way the layers run there, from the structure tensor. The path should run along with them
  spacing    sheets lie about SPACING voxels apart. This only decides between places that look alike

Semi-global matching (Hirschmüller 2008), known from stereo cameras, finds one depth per place that fits all three. Usually it
charges for every change of depth. Here it charges only for changes that do not follow the layers.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .surface import GRID

COARSE = 2  # the path is found on every second surface point


@dataclass(frozen=True)
class Settings:
    """Chosen on windings 45 to 49 of PHerc. 0139, at 9.362 µm."""

    before: int = 15  # layers in front of the surface we start from
    nearest: int = 4  # voxels behind the starting surface where the next sheet is looked for
    farthest: int = 30
    spacing: float = 13  # usual distance between two sheets, in voxels
    spacing_cost: float = 3  # each voxel away from it, after the first two
    bend_cost: float = 100  # each voxel by which a step leaves the direction of the layers
    jump_cost: float = 800  # the most that one step can cost
    sure: float = 1000  # lead over the next best sheet; below this the path is a guess

    @property
    def layers(self) -> int:
        return self.before + self.farthest + 21  # what follow() and the ink reader need


def shrink(stack: np.ndarray) -> np.ndarray:
    """The stack at one value per surface point."""
    return np.stack([ndimage.gaussian_filter(layer.astype(np.float32), 1.5)[::GRID, ::GRID] for layer in stack])


def edges(small: np.ndarray, layers: np.ndarray, inwards: bool) -> np.ndarray:
    """Brightness of the four layers up to each layer, minus the three after the next one. Reversed when going outwards."""
    soft = ndimage.gaussian_filter1d(np.stack([ndimage.gaussian_filter(layer, 1) for layer in small]), 0.7, axis=0)
    if inwards:
        return np.stack([soft[k - 3 : k + 1].mean(0) - soft[k + 2 : k + 5].mean(0) for k in layers])
    return np.stack([soft[k : k + 4].mean(0) - soft[k - 4 : k - 1].mean(0) for k in layers])


def directions(small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How many layers the papyrus climbs per surface point, down and to the right, from the structure tensor."""
    dz, dy, dx = np.gradient(ndimage.gaussian_filter(small, 1))
    smooth = lambda a: ndimage.gaussian_filter(a, 2.5)
    strength = smooth(dz * dz) + 2  # the constant keeps empty places from giving wild directions
    return np.clip(-smooth(dz * dy) / strength, -3, 3), np.clip(-smooth(dz * dx) / strength, -3, 3)


def match(cost: np.ndarray, climb: tuple[np.ndarray, np.ndarray], bend_cost: float, jump_cost: float) -> np.ndarray:
    """Semi-global matching along ``climb``. Returns the total cost of every depth at every place."""
    total, index = np.zeros_like(cost), np.arange(len(cost))[:, None]
    for upright in (False, True):
        turn = (lambda a: a.transpose(0, 2, 1)) if upright else (lambda a: a)
        for way in (1, -1):
            line, slope = turn(cost)[:, ::way].copy(), way * turn(climb[1 if upright else 0])[:, ::way]
            for i in range(1, line.shape[1]):
                best = line[:, i - 1].min(0)
                reach = np.minimum(line[:, i - 1], best + jump_cost)
                for _ in range(2):
                    beside = np.pad(reach, ((1, 1), (0, 0)), constant_values=1e9)
                    reach = np.minimum(reach, np.minimum(beside[:-2], beside[2:]) + bend_cost)
                came = np.clip(index - slope[:, i], 0, len(cost) - 1)  # the depth that the layers here come from
                low = np.floor(came).astype(int)
                high, part = np.minimum(low + 1, len(cost) - 1), came - low
                line[:, i] += np.take_along_axis(reach, low, 0) * (1 - part) + np.take_along_axis(reach, high, 0) * part - best
            total += turn(line[:, ::way])
    return total


def trace(small: np.ndarray, before: int, inwards: bool = True, settings: Settings = Settings()) -> tuple[np.ndarray, np.ndarray]:
    """Voxels to the next sheet, and how far ahead that sheet is of the next best one. One value per COARSE surface points."""
    depths = np.arange(settings.nearest, settings.farthest + 1)
    edge = np.clip(edges(small, before + depths, inwards), -20, 60)
    climb = [COARSE * a[before + depths] for a in directions(small)]
    missing = small[before] == 0
    for a in (edge, *climb):
        a[:, missing] = 0
    thin = (slice(None), slice(None, None, COARSE), slice(None, None, COARSE))
    away = np.maximum(abs(depths - settings.spacing) - 2, 0)[:, None, None]
    total = match(settings.spacing_cost * away - edge[thin], tuple(a[thin] for a in climb), settings.bend_cost, settings.jump_cost)
    path = total.argmin(0)
    other = np.where(abs(np.arange(len(depths))[:, None, None] - path) <= 4, np.inf, total).min(0)
    depth = ndimage.gaussian_filter((ndimage.median_filter(path, 3) + settings.nearest).astype(np.float32), 1)
    return depth, ndimage.gaussian_filter((other - total.min(0)).astype(np.float32), 4)


def spread(coarse: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """From every COARSE surface points to every one."""
    at = np.stack(np.meshgrid(*(np.arange(n, dtype=np.float32) / COARSE for n in shape), indexing="ij"))
    return ndimage.map_coordinates(coarse, at, order=1, mode="nearest")


def follow(stack: np.ndarray, inwards: bool = True, settings: Settings = Settings()) -> tuple[np.ndarray, np.ndarray]:
    """``stack`` runs from the starting surface towards the next sheet, with the surface on layer ``settings.before``.

    Returns, for every surface point, the voxels to the written side of the next sheet and how sure that is."""
    small = shrink(stack)
    depth, sure = trace(small, settings.before, inwards, settings)
    return spread(depth, small.shape[1:]), spread(sure, small.shape[1:])


def layers_along(stack: np.ndarray, depth: np.ndarray, settings: Settings = Settings(), half: int = 15) -> np.ndarray:
    """2 * half + 1 layers around the followed side, resampled from the stack."""
    result = np.zeros((2 * half + 1, *stack.shape[1:]), np.uint8)
    for top in range(0, stack.shape[1], 256):
        part = stack[:, top : top + 256].astype(np.float32)
        y, x = np.mgrid[: part.shape[1], : part.shape[2]].astype(np.float32)
        middle = settings.before + ndimage.map_coordinates(depth, [(y + top) / GRID, x / GRID], order=1, mode="nearest")
        for k in range(len(result)):
            layer = ndimage.map_coordinates(part, [middle + k - half, y, x], order=1, mode="nearest")
            result[k, top : top + 256] = np.where((part == 0).all(0), 0, layer.round())
    return result
