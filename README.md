# nextsheet

**You have one good surface in a Herculaneum scroll. This finds the sheet behind it, from the CT scan alone.**

Tracing a clean surface through a rolled papyrus is slow. But once somebody has one, the sheets next to it run almost parallel, only 0.1 to 0.2 mm away. `nextsheet` starts from a surface you trust and finds the written side of the next sheet. It takes a tifxyz and gives back a tifxyz, so you can open the result in VC3D, render it, read ink on it, or start from it again to walk one sheet further.

![The scan of PHerc. 0139 cut across its sheets at six heights](docs/good_place.png)

*PHerc. 0139, from winding 42 to its neighbour 41, 14 mm wide. Blue: where we start. Orange: the sheet that nextsheet finds. Red: where it says that it is guessing. Green: the neighbour as others traced it. Scan and surfaces: Vesuvius Challenge and connaaa, CC BY-NC 4.0.*

## How it works

1. The scan is flattened along your surface and up to about 0.3 mm behind it.
2. A scroll is rolled with the writing inside. Going towards the middle, the written side of a sheet is where papyrus ends and air begins. Every point gets a score for such an edge at every depth.
3. The direction of the papyrus layers is measured everywhere with a structure tensor.
4. **Semi-global matching**, the method stereo cameras use to judge distance, picks one depth per point. The path has to follow clear edges and run along with the layers. That carries it across places where two sheets touch and there is no edge to see.
5. The tool also says where it was guessing: `sure.tif` holds how far the chosen sheet is ahead of the next best one.

No ink reading is used to find the sheet, so ink found on it afterwards was not what led the tool there.

## How well it works

PHerc. 0139 has neighbouring windings that are already traced. The benchmark starts on one, looks for the next, and counts how many points land within 3 voxels (0.03 mm) of the traced neighbour. Sheets lie about 13 voxels apart.

| 8 places of 14 x 14 mm, windings 41 to 44 | On the right sheet | 95% range | Worst place |
|---|---:|---:|---:|
| **nextsheet** | **71%** | 64 to 77% | 51% |
| nextsheet, where it is sure (63% of the area) | 82% | 78 to 86% | 72% |
| nextsheet, where it is guessing | 51% | 46 to 56% | 42% |
| the same distance everywhere, set to the true median of each place | 50% | 45 to 54% | 37% |
| the clearest edge at each point, without matching | 48% | 42 to 54% | 36% |

It beats both simpler ways at all 8 places.

How to read this:

- The settings were chosen on windings 45 to 49, where the same score is 73%, and then frozen. An earlier version had been scored on windings 41 to 44 too (57% over all 18 places), and one of its pictures from there was looked at to find its weak points. No setting was chosen on them.
- This is one scroll and one step from sheet to sheet.
- The traced neighbours are not perfect. In crushed places they leave their sheet too, so 100% cannot be reached.
- Points whose neighbour is less than 5 or more than 29 voxels away are left out: 5 to 29% of each place. Where the gap is wider, the path runs through empty air. That shows in the worst place, below.

<details><summary>The worst of the 8 places</summary>

![The worst place: wide gaps and crushed sheets](docs/worst_place.png)

*From winding 43 to 42. Same colours. In rows 436 and 656 the next sheet is further away than the tool looks.*
</details>

## Use it

It needs Python 3.14 and the `vesuvius` package from [villa](https://github.com/ScrollPrize/villa), which reads the scans over the network. It was tested with commit `adbc99a`:

```sh
git clone https://github.com/ScrollPrize/villa && git -C villa checkout adbc99a
cd villa/vesuvius && uv sync --extra models     # on a Mac, first: brew install ninja pkgconf boost concurrentqueue c-blosc c-blosc2 zstd lz4 nlohmann-json libtiff libpng jpeg-turbo
source .venv/bin/activate
```

Then, inside this folder:

```sh
# the next sheet towards the middle of the scroll
python -m nextsheet follow path/to/surface.tifxyz https://.../scan.zarr out

# three sheets, each from the one before, on a 2000 x 2000 voxel part of the surface
python -m nextsheet follow surface.tifxyz scan.zarr out --sheets 3 --window 0 0 2000 2000

# read ink on what was found, front and back (Reader V5; use --device cuda or cpu if you have no Apple GPU)
python -m nextsheet ink out/sheet_1
```

The surface must be in voxels of the scan you name. OME-Zarr scans work, and so do the `.vcd3d.zarr` scans of December 2026. The settings were made on a 9.362 µm scan, where sheets lie about 13 voxels apart (`--spacing`). For finer scans use `--level` and a surface in voxels of that level.

| In `out/sheet_1/` | |
|---|---|
| `x.tif` `y.tif` `z.tif` `meta.json` | the next sheet as tifxyz, one point every 4 voxels |
| `sure.tif` | how far this sheet is ahead of the next best one. Below 1000 the path is a guess |
| `cuts.png` | the scan cut across the sheets, with the path drawn in. **Look at this first** |
| `layers/00.tif` to `30.tif` | the flattened sheet, outer face first, ready for ink models |
| `ink_front.png` `ink_back.png` | after `ink`. Real writing shows on the front only |

## Where it is weak

- It trusts the surface you give it. If that one jumps between sheets, the result jumps too.
- Where sheets touch over a wide area, the path is a guess. Those places are red in `cuts.png` and low in `sure.tif`.
- Where the next sheet is torn away or more than 30 voxels off, it finds something else, or runs through the gap.
- Errors add up when walking several sheets. The benchmark measures one step only.
- The middle of the scroll is taken to be the middle of the scan. If your surface lies close to it, pass `--centre Y X`.

## Check it yourself

```sh
python -m bench.neighbours     # windings that no setting was chosen on; downloads ten surfaces and small parts of one scan
python -m pytest tests         # made-up sheets with a known answer
```

## Credits

- Scans: [Vesuvius Challenge](https://scrollprize.org), CC BY-NC 4.0. Scan reading: `vesuvius` and `vc_reader` from [villa](https://github.com/ScrollPrize/villa), MIT
- Benchmark surfaces: windings 40 to 49 of PHerc. 0139 by the Vesuvius Challenge, [corrected by connaaa](https://huggingface.co/datasets/connaaa/PHerc0139-windings-40-49-layerslip) with [layerslip](https://github.com/cwklurks/layerslip) by cwklurks, CC BY-NC 4.0
- Ink: [Reader V5](https://github.com/DomRusso2/reader-v5) by Domenico Russo. The network code in `nextsheet/reader_v5` is an unchanged copy (MIT, its licence is included). The weights are CC BY-NC 4.0 and are downloaded, not included
- Semi-global matching: Heiko Hirschmüller, *Stereo Processing by Semiglobal Matching and Mutual Information*, IEEE TPAMI 30(2), 2008
- First tried on PHerc. 358, behind surface [X5c](https://github.com/l-pommeret/PHerc0358-first-letters) by The Greek Library Team (Jules Deret, Thibault Wagret, Luc Pommeret), meshes CC BY-NC 4.0
- Written with the help of Claude (Anthropic)

The code is MIT.
