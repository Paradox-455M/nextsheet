"""Start on one winding of PHerc. 0139. How often does the tool land on the winding next to it?

Windings 40 to 49 of PHerc. 0139 are published by the Vesuvius Challenge, and connaaa has published them again with their
jumps to neighbouring sheets undone (huggingface.co/datasets/connaaa/PHerc0139-windings-40-49-layerslip, CC BY-NC 4.0). They
lie in the 9.362 µm scan. For every winding with a known inner neighbour, the tool starts on the winding and looks for the
next sheet towards the middle.

The settings were chosen on windings 45 to 49, so the score comes from windings 41 to 44 only. An earlier version of the tool
was scored on all of them, and that is how its weak points were found.

Two simpler ways are measured on the same places:
  constant   the same distance everywhere, set to the true median of each place. Nobody has that number in practice
  clearest   the clearest edge at each point on its own, without semi-global matching

The truth is not perfect: the corrected windings come from a surface prediction and still leave their sheet in places. Points
where the true neighbour is not 5 to 29 voxels away are left out, because the tool does not search there. Their share is printed.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, snapshot_download
from scipy import ndimage
from scipy.spatial import cKDTree

from nextsheet import pictures, surface
from nextsheet.follow import Settings, edges, follow, shrink
from nextsheet.scan import flatten, open_scan

DATASET = "connaaa/PHerc0139-windings-40-49-layerslip"
SCAN = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
SIZE = 1536  # voxels, about 14 mm
PLACES = 2  # per pair of windings
REACH = (5, 29)  # voxels
TEST = range(41, 45)
NEAR = 3  # voxels: counts as on the right sheet; a sheet and its gap take about 10 to 15


def distance_along(points: np.ndarray, direction: np.ndarray, tree: cKDTree, reach: np.ndarray) -> np.ndarray:
    """Voxels along ``direction`` from each point to the other surface, NaN where it is not met."""
    best, found = np.full(points.shape[:2], 2.5, np.float32), np.full(points.shape[:2], np.nan, np.float32)
    good = np.isfinite(points).all(-1) & np.isfinite(direction).all(-1)
    for step in reach:  # the other surface has a point every 6 voxels, so the nearest one is refined below
        away, _ = tree.query(points[good] + direction[good] * step, distance_upper_bound=2.5)
        value, where = np.full(points.shape[:2], np.inf, np.float32), found
        value[good] = away
        closer = value < best
        best[closer], where[closer] = value[closer], step
    return found


def windings() -> dict[int, Path]:
    files = [f for f in HfApi().list_repo_files(DATASET, repo_type="dataset") if re.search(r"w04\d[^/]*/([xyz]\.tif|meta\.json)$", f)]
    root = Path(snapshot_download(DATASET, repo_type="dataset", allow_patterns=files))
    return {int(re.search(r"w(04\d)", Path(f).parent.name).group(1)): root / Path(f).parent for f in files if f.endswith("x.tif")}


def dense(points: np.ndarray, spacing: float, every: float = 2) -> np.ndarray:
    """Points of a surface close enough together to measure distances to it."""
    shape = [int((n - 1) * spacing / every) + 1 for n in points.shape[:2]]
    at = np.stack(np.meshgrid(*(np.arange(n, dtype=np.float32) * every / spacing for n in shape), indexing="ij"))
    fine = np.stack([ndimage.map_coordinates(points[..., k], at, order=1, cval=np.nan) for k in range(3)], -1).reshape(-1, 3)
    return fine[np.isfinite(fine).all(-1)]


def places(points: np.ndarray, spacing: float, other: np.ndarray, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Random squares, not overlapping, that lie on papyrus and have the other winding close by almost everywhere."""
    size, tree, found = int(SIZE / spacing), cKDTree(other[::7]), []
    for _ in range(400):
        if len(found) == PLACES or min(points.shape[:2]) <= size:
            break
        y, x = (int(rng.integers(0, n - size)) for n in points.shape[:2])
        some = points[y : y + size : 16, x : x + size : 16].reshape(-1, 3)
        if any(abs(y - a) < size and abs(x - b) < size for a, b in found) or not np.isfinite(some).all(-1).mean() > 0.98:
            continue
        if (tree.query(some[np.isfinite(some).all(-1)])[0] < 40).mean() > 0.9:
            found.append((y, x))
    return found


def height(points: np.ndarray) -> tuple[float, float]:
    return float(np.nanmin(points[..., 0])), float(np.nanmax(points[..., 0]))


def middle_of(points: np.ndarray, low: float, high: float) -> np.ndarray:
    """The middle (y, x) of a whole winding between two heights: a winding runs once around the scroll."""
    level = points[(points[..., 0] >= low) & (points[..., 0] <= high)][:, 1:]
    return (level.min(0) + level.max(0)) / 2


def judge(depth: np.ndarray, truth: np.ndarray, asked: np.ndarray) -> dict:
    off = abs(depth - truth)[asked]
    if not off.size:
        return {"on_sheet": None, "median_off": None}
    return {"on_sheet": round(float((off <= NEAR).mean()), 4), "median_off": round(float(np.median(off)), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("bench/results"))
    parser.add_argument("--practice", action="store_true", help="score the windings that the settings were chosen on instead")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    settings, rng = Settings(), np.random.default_rng(0)
    print("== windings 40 to 49", flush=True)
    folders, volume = windings(), open_scan(SCAN)
    loaded = {n: surface.load(f) for n, f in sorted(folders.items())}
    radius = {n: float(np.nanmedian(np.linalg.norm(p[::20, ::20, 1:] - middle_of(p[::20, ::20], *height(p[::20, ::20])), axis=-1))) for n, (p, _) in loaded.items()}
    inner = -1 if np.polyfit(list(radius), list(radius.values()), 1)[0] > 0 else 1  # which way the numbers run
    file, rows = args.out / ("practice.json" if args.practice else "neighbours.json"), []
    for number, (points, spacing) in loaded.items():
        if number + inner not in loaded:
            continue
        other, size = dense(*loaded[number + inner]), int(SIZE / spacing)
        for place, (y, x) in enumerate(places(points, spacing, other, rng)):
            if (number in TEST) == args.practice:
                continue  # the places are drawn for every winding, so they are the same in every run
            name = f"w{number:03d}_to_w{number + inner:03d}_{place + 1}"
            print(f"== {name}", flush=True)
            part = surface.resample(points[y : y + size + 1, x : x + size + 1], spacing)
            towards = -1 if surface.points_away(part, middle_of(points, *height(part))) else 1
            low, high = (f(part.reshape(-1, 3), axis=0) for f in (np.nanmin, np.nanmax))
            tree = cKDTree(other[((other > low - 60) & (other < high + 60)).all(-1)])
            truth = distance_along(part, towards * surface.normals(part), tree, np.arange(0, 45, 0.5, dtype=np.float32))
            stack = flatten(volume, part, towards * (np.arange(settings.layers, dtype=np.float32) - settings.before))
            depth, sureness = follow(stack, True, settings)
            search = np.arange(settings.nearest, settings.farthest + 1)
            alone = search[edges(shrink(stack), settings.before + search, True).argmax(0)].astype(np.float32)
            on = stack[settings.before, :: surface.GRID, :: surface.GRID] > 0
            asked = on & (truth >= REACH[0]) & (truth <= REACH[1])
            if asked.mean() < 0.3:
                print("  left out: the neighbour is hardly ever within reach here", flush=True)
                continue
            sure, middle = sureness >= settings.sure, float(np.median(truth[asked]))
            row = {"place": name, "asked": round(float(asked.sum() / max(on.sum(), 1)), 4), "true_distance": round(middle, 1),
                   "nextsheet": judge(depth, truth, asked), "clearest": judge(alone, truth, asked), "constant": judge(np.full_like(truth, middle), truth, asked),
                   "sure_share": round(float(sure[asked].mean()), 4), "nextsheet_where_sure": judge(depth, truth, asked & sure),
                   "nextsheet_where_guess": judge(depth, truth, asked & ~sure)}
            rows.append(row)
            pictures.cuts(stack, depth, sureness, settings.before, settings.sure, args.out / f"{name}.png", other=truth)
            print("  on the right sheet: " + ", ".join(f"{way} {row[way]['on_sheet']:.0%}" for way in ("nextsheet", "clearest", "constant")), flush=True)
            file.write_text(json.dumps({"places": rows}, indent=2) + "\n")
    if not rows:
        raise SystemExit("No place could be measured.")

    picks = rng.integers(len(rows), size=(5000, len(rows)))
    print(f"\nWithin {NEAR} voxels of the true next sheet, {len(rows)} places of {SIZE * 9.362e-3:.0f} x {SIZE * 9.362e-3:.0f} mm\n{'':26}{'average':>9}{'95% range':>16}{'worst place':>13}")
    summary = {}
    for way in ("nextsheet", "nextsheet_where_sure", "nextsheet_where_guess", "clearest", "constant"):
        values = np.array([row[way]["on_sheet"] for row in rows], float)
        low, high = np.nanpercentile(np.nanmean(values[picks], 1), [2.5, 97.5])
        summary[way] = {"average": round(float(np.nanmean(values)), 4), "range": [round(float(low), 4), round(float(high), 4)], "worst": float(np.nanmin(values))}
        print(f"{way.replace('_', ' '):26}{np.nanmean(values):9.1%}{f'{low:.0%} to {high:.0%}':>16}{np.nanmin(values):13.1%}")
    summary["better_than_constant_at"] = sum(row["nextsheet"]["on_sheet"] > row["constant"]["on_sheet"] for row in rows)
    summary["better_than_clearest_at"] = sum(row["nextsheet"]["on_sheet"] > row["clearest"]["on_sheet"] for row in rows)
    print(f"\nnextsheet beats the constant distance at {summary['better_than_constant_at']} and the clearest edge at {summary['better_than_clearest_at']} of {len(rows)} places.")
    file.write_text(json.dumps({"places": rows, "summary": summary}, indent=2) + "\n")
    print(f"Pictures: {args.out}/*.png. Orange or red is the tool, green is the true neighbour.")


if __name__ == "__main__":
    main()
