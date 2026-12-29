"""Made-up sheets with a known answer: the path must stay on the next sheet, also where two sheets touch."""
import numpy as np

from nextsheet.follow import Settings, follow, layers_along
from nextsheet.surface import GRID, load, normals, resample, save

SETTINGS = Settings()


def sheets(inwards: bool, touching: bool) -> tuple[np.ndarray, np.ndarray]:
    """Our own sheet, a gap, then wavy sheets behind it. Returns the stack and the true distance per surface point."""
    y, x = np.mgrid[:240, :400].astype(np.float32)
    own = 6.0 if not inwards else 0.0  # going outwards our own sheet lies ahead of us
    near = own + 5 + 2 * np.sin(x / 40) + np.cos(y / 50)  # where the next sheet begins
    if touching:
        near = np.where((abs(x - 200) < 20) & (abs(y - 120) < 40), own, near)  # no gap here
    far = own + 5 + 2 * np.sin(x / 40) + np.cos(y / 50) + 6  # where it ends
    k = np.arange(SETTINGS.layers, dtype=np.float32)[:, None, None] - SETTINGS.before
    ours = (k <= 0) if inwards else (k >= 0) & (k < own)
    papyrus = ours | ((k >= near) & (k < far)) | ((k >= far + 5) & (k < far + 11))
    noise = np.random.default_rng(0).normal(0, 12, papyrus.shape)
    stack = np.clip(np.where(papyrus, 120, 35) + noise, 1, 255).astype(np.uint8)
    return stack, ((far - 1) if inwards else near)[::GRID, ::GRID]


def test_inwards_and_outwards():
    for inwards in (True, False):
        stack, truth = sheets(inwards, touching=False)
        depth, sure = follow(stack, inwards)
        assert (abs(depth - truth) < 2).mean() > 0.97
        assert (sure > SETTINGS.sure).mean() > 0.8


def test_touching_sheets():
    stack, truth = sheets(True, touching=True)
    depth, _ = follow(stack)
    assert (abs(depth - truth) < 2).mean() > 0.97


def test_layers_are_centred_on_the_found_side():
    stack, _ = sheets(True, touching=False)
    layers = layers_along(stack, follow(stack)[0]).astype(float)
    assert layers[13:15].mean() > 100 and layers[17:19].mean() < 50


def test_surface_round_trip(tmp_path):
    y, x = np.mgrid[:30, :40].astype(np.float32)
    points = np.stack([500 + 20 * y, 700 + 20 * x, np.full_like(x, 900)], -1)
    fine = resample(points, 20)
    assert np.allclose(fine[5, 10], (520, 740, 900)) and np.allclose(abs(normals(fine)[..., 2]), 1)
    save(tmp_path / "s", fine)
    back, spacing = load(tmp_path / "s")
    assert spacing == GRID and np.allclose(back, fine)
