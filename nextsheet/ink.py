"""Read ink on flattened layers with Reader V5 (Domenico Russo), from the front and from the back.

The network and its tiling are copied unchanged from github.com/DomRusso2/reader-v5 at commit 6b9b3d2 (MIT). The weights are
CC BY-NC 4.0 and are downloaded, not included here. Writing sits on one side of a sheet, so real ink should show from the
front only. The reading from the back shows how much ink the model imagines.
"""
import hashlib
from pathlib import Path

import numpy as np

REPO, FILE = "domenicor046/reader-v5", "reader-v5.pt"
SHA256 = "f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826"
SURE = 0.78  # on PHerc. 1447, 96 to 100% of the marks above this are ink in the human labels


def read(layers: np.ndarray, device: str, batch: int = 2) -> dict[str, np.ndarray]:
    """``layers`` runs from the outer face of the sheet to the inner one."""
    from huggingface_hub import hf_hub_download

    from .reader_v5.infer import read_slab
    from .reader_v5.network import load_reader

    weights = Path(hf_hub_download(REPO, FILE))
    if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{weights} does not match its published hash, so it was not opened")
    model, readings = load_reader(weights, device), {}
    for side in ("front", "back"):
        print(f"  reading the {side}", flush=True)
        readings[side] = np.where(layers[len(layers) // 2] > 0, read_slab(model, layers, reverse=side == "back", batch_size=batch, device=device)[0], 0)
    return readings


def picture(reading: np.ndarray) -> np.ndarray:
    return (255 * (1 - np.clip((reading - 0.3) / 0.5, 0, 1))).astype(np.uint8)
