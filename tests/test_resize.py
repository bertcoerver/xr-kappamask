"""The numpy copy of GraphicsMagick's Sinc resize."""

import shutil
import subprocess

import numpy as np
import pytest

from xr_kappamask._resize import QUANTUM, resize, weights


def test_weights_spread_each_output_pixel_over_at_most_eight_inputs():
    w = weights(256, 512)
    assert w.shape == (512, 256)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert ((w != 0).sum(axis=1) <= 8).all()


def test_weights_of_the_first_pixel_follow_the_formula():
    # Twice as large: output pixel 0 is centred on 0.25, and reaches inputs 0 to 3.
    x = np.arange(4) - 0.25 + 0.5
    expected = (0.42 + 0.5 * np.cos(np.pi * x / 4) + 0.08 * np.cos(np.pi * x / 2)) * np.sinc(x)
    np.testing.assert_allclose(weights(256, 512)[0, :4], expected / expected.sum())
    assert not weights(256, 512)[0, 4:].any()


def test_a_flat_image_stays_flat():
    for n in (256, 85):
        assert (resize(np.full((n, n), 1234, np.uint16), 512) == 1234).all()


def test_an_image_of_the_right_size_is_left_alone():
    image = np.arange(512 * 512, dtype=np.uint16).reshape(512, 512)
    assert (resize(image, 512) == image).all()


def test_overshoot_is_clamped_to_sixteen_bits():
    # The filter rings at an edge: beyond 65535 on the bright side, below 0 on the dark side.
    image = np.zeros((256, 256), np.uint16)
    image[:, 128:] = QUANTUM
    out = resize(image, 512)
    assert out.dtype == np.uint16 and out.max() == QUANTUM and out.min() == 0


def test_leading_dimensions_are_bands():
    rng = np.random.default_rng(0)
    bands = rng.integers(0, QUANTUM, (3, 85, 85)).astype(np.uint16)
    out = resize(bands, 512)
    assert out.shape == (3, 512, 512)
    assert (out[1] == resize(bands[1], 512)).all()


def _pgm(path, image=None):
    if image is not None:
        path.write_bytes(b"P5\n%d %d\n255\n" % image.shape[::-1] + image.astype(np.uint8).tobytes())
        return None
    _, size, _, data = path.read_bytes().split(b"\n", 3)
    columns, rows = map(int, size.split())
    return np.frombuffer(data, np.uint8).reshape(rows, columns)


@pytest.mark.skipif(shutil.which("gm") is None, reason="needs GraphicsMagick's gm")
@pytest.mark.parametrize("n", [256, 85])
def test_it_is_graphicsmagick_to_the_bit(tmp_path, n):
    # Against the program itself, through 8-bit files. An 8-bit build (conda-forge's)
    # computes at 8 bits; a 16-bit one (Homebrew's) reads a value v as 257 v,
    # computes at 16 bits and writes the result divided by 257, rounded down.
    image = np.random.default_rng(n).integers(0, 256, (n, n))
    _pgm(tmp_path / "in.pgm", image)
    subprocess.run(["gm", "convert", str(tmp_path / "in.pgm"), "-filter", "Sinc", "-resize", "512x512!",
                    str(tmp_path / "out.pgm")], check=True)
    version = subprocess.run(["gm", "version"], check=True, capture_output=True, text=True).stdout
    depth = next((d for d in ("Q8", "Q16") if f" {d} " in version.splitlines()[0]), None)
    if depth == "Q8":
        ours = resize(image, 512, quantum=255)
    elif depth == "Q16":
        ours = resize(image * 257, 512) // 257
    else:
        pytest.skip(f"a GraphicsMagick of neither 8 nor 16 bits: {version.splitlines()[0]}")
    assert (ours == _pgm(tmp_path / "out.pgm")).all()


def test_resizes_from_several_threads_are_those_of_one():
    # The mask is computed from threads, and a BLAS that is not safe there
    # returns garbage without a word; see _ONE_AT_A_TIME.
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(0)
    blocks = [rng.integers(0, 12000, (6, 256, 256), dtype=np.uint16) for _ in range(16)]
    alone = [resize(block, 512) for block in blocks]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(lambda block: resize(block, 512), blocks))
    assert all((a == b).all() for a, b in zip(alone, together))


def test_a_band_already_at_size_is_clamped_and_rounded_as_a_resized_one():
    image = np.array([[-5.0, 1000.7], [70000.0, 12.2]])
    assert (resize(image, 2) == [[0, 1001], [65535, 12]]).all()
    whole = np.arange(4, dtype=np.uint16).reshape(2, 2)
    assert resize(whole, 2) is whole
