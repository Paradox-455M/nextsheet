"""Follow the sheet behind a traced surface.

    python -m nextsheet follow SURFACE SCAN OUT     find the next sheet towards the middle of the scroll
    python -m nextsheet ink OUT/sheet_1             read ink on it, front and back

SURFACE is a tifxyz folder in voxels of SCAN. SCAN is the address or path of a Zarr scan.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # some 3D steps do not exist on Apple GPUs; must precede torch

import argparse
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from . import ink, pictures, surface
from .follow import Settings, follow, layers_along


def run_follow(args: argparse.Namespace) -> None:
    from .scan import flatten, open_scan

    points, spacing = surface.load(args.surface)
    if args.window:
        top, left, height, width = (int(round(v / spacing)) for v in args.window)
        points = points[top : top + height + 1, left : left + width + 1]
    points, scan, settings = surface.resample(points, spacing), open_scan(args.scan, args.level), Settings(farthest=args.farthest, spacing=args.spacing)
    inwards = not args.outwards
    centre = args.centre or (scan.shape[1] / 2, scan.shape[2] / 2)
    for number in range(1, args.sheets + 1):
        out = args.out / f"sheet_{number}"
        print(f"== sheet {number}", flush=True)
        towards = (-1 if surface.points_away(points, centre) else 1) * (1 if inwards else -1)
        stack = flatten(scan, points, towards * (np.arange(settings.layers, dtype=np.float32) - settings.before))
        if not stack.any():
            raise SystemExit("The scan is empty along this surface. Is the surface in voxels of this scan?")
        depth, sure = follow(stack, inwards, settings)
        on = stack[settings.before, :: surface.GRID, :: surface.GRID] > 0
        points = points + towards * surface.normals(points) * depth[..., None]
        surface.save(out, points, source=str(args.surface), scan=args.scan, sheets_away=number if inwards else -number)
        tifffile.imwrite(out / "sure.tif", np.where(on, sure, 0).astype(np.float32))
        pictures.cuts(stack, depth, sure, settings.before, settings.sure, out / "cuts.png")
        layers = layers_along(stack, depth, settings)
        (out / "layers").mkdir(exist_ok=True)
        for k, layer in enumerate(layers if inwards else layers[::-1]):  # always from the outer face to the inner one
            tifffile.imwrite(out / "layers" / f"{k:02d}.tif", layer, compression="zlib")
        low, middle, high = np.percentile(depth[on], [5, 50, 95])
        print(f"  {middle:.0f} voxels away ({low:.0f} to {high:.0f}); sure on {(sure[on] >= settings.sure).mean():.0%}", flush=True)
    print(f"Look at {out}/cuts.png before trusting a sheet.")


def run_ink(args: argparse.Namespace) -> None:
    layers = np.stack([tifffile.imread(path) for path in sorted((args.sheet / "layers").glob("*.tif"))])
    for side, reading in ink.read(layers, args.device, args.batch_size).items():
        np.save(args.sheet / f"ink_{side}.npy", reading.astype(np.float16))
        Image.fromarray(ink.picture(reading)).save(args.sheet / f"ink_{side}.png")
        print(f"  {side}: very sure marks on {(reading[layers[len(layers) // 2] > 0] >= ink.SURE).mean():.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="nextsheet", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    go = commands.add_parser("follow", help="find the next sheet")
    go.add_argument("surface", type=Path)
    go.add_argument("scan")
    go.add_argument("out", type=Path)
    go.add_argument("--sheets", type=int, default=1, help="how many sheets to walk, each from the one before")
    go.add_argument("--outwards", action="store_true", help="walk away from the middle of the scroll")
    go.add_argument("--farthest", type=int, default=Settings.farthest, help="voxels searched behind the surface")
    go.add_argument("--spacing", type=float, default=Settings.spacing, help="usual distance between two sheets, in voxels")
    go.add_argument("--window", type=float, nargs=4, metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"), help="only this part of the surface, in voxels")
    go.add_argument("--centre", type=float, nargs=2, metavar=("Y", "X"), help="middle of the scroll near the surface")
    go.add_argument("--level", default="0", help="resolution level of the scan")
    go.set_defaults(run=run_follow)
    read = commands.add_parser("ink", help="read ink with Reader V5")
    read.add_argument("sheet", type=Path)
    read.add_argument("--device", default="mps", help="mps, cuda or cpu")
    read.add_argument("--batch-size", type=int, default=2)
    read.set_defaults(run=run_ink)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
