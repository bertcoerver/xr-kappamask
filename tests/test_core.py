"""Sub-tile lattice, band preparation and mosaic, with a stand-in for the network."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

import xr_kappamask as xk
from xr_kappamask import core


# -- the lattice ----------------------------------------------------------------------

def test_a_scene_has_upstreams_23_subtiles_a_side():
    tiles = xk.subtiles(10980)
    assert len(tiles) == 23
    assert len(xk.subtiles(496)) == 1 and len(xk.subtiles(512)) == 2
    assert tiles[0] == (0, 0, 496) and tiles[1] == (480, 496, 976)
    assert tiles[-1] == (10560, 10576, 10980)


@pytest.mark.parametrize("size", [100, 480, 496, 497, 512, 992, 1000, 10980])
def test_what_the_subtiles_keep_covers_the_axis_once(size):
    tiles = xk.subtiles(size)
    assert tiles[0][1] == 0 and tiles[-1][2] == size
    assert all(a[2] == b[1] for a, b in zip(tiles, tiles[1:]))
    # Every kept pixel lies within the 512 its sub-tile reads.
    assert all(start <= keep_from < keep_to <= start + 512 for start, keep_from, keep_to in tiles)


def test_a_subtile_reads_512_256_and_85_pixels():
    assert core._window(480, 10) == slice(480, 992)
    assert core._window(480, 20) == slice(240, 496)
    assert core._window(480, 60) == slice(80, 165)        # 80 and 5.33 of overlap, cut to 5


# -- a scene and a stand-in network ---------------------------------------------------

#: The largest scene that is one sub-tile: at 512 pixels a second one starts at 480.
ONE = 496


def _scene(rows=ONE, columns=ONE, level="L2A", lazy=True, fill=None):
    """Three grids of one scene; each band holds its own number unless ``fill`` gives the 10 m values."""
    grids = {10: {}, 20: {}, 60: {}}
    for i, band in enumerate(xk.LEVELS[level]["bands"]):
        r = xk.RESOLUTION[band]
        shape = (-(-rows // (r // 10)), -(-columns // (r // 10)))
        values = np.full(shape, 1000 * (i + 1), np.uint16)
        if fill is not None and r == 10:
            values = fill.astype(np.uint16)
        grids[r][band] = (("y", "x"), da.from_array(values, chunks=256) if lazy else values)
    return [xr.Dataset(grids[r]) for r in (10, 20, 60)]


class _Network:
    """Records what it is fed; calls a pixel class 1 where the first band of the network is bright."""

    def __init__(self):
        self.fed = []

    def get_inputs(self):
        return [type("Input", (), {"name": "bands"})()]

    def run(self, _, feed):
        x = feed["bands"]
        self.fed.append(x)
        probability = np.zeros(x.shape[:3] + (6,), np.float32)
        np.put_along_axis(probability, (x[..., :1] > 0.5).astype(int) + 0, 1.0, axis=-1)
        return [probability]


@pytest.fixture
def network(monkeypatch):
    net = _Network()
    monkeypatch.setattr(core, "_session", lambda path: net)
    return net


def test_the_bands_reach_the_network_in_its_order_and_scale(network):
    xk.kappamask(*_scene()).compute()
    (fed,) = network.fed
    assert fed.shape == (1, 512, 512, 14) and fed.dtype == np.float32
    # Band i holds 1000 * (i + 1): its digital number over 65535, over its maximum.
    expected = 1000 * np.arange(1, 15) / 65535 / np.asarray(xk.LEVELS["L2A"]["maximum"])
    np.testing.assert_allclose(fed[0, 100, 100], expected, rtol=1e-6)


def test_offsets_shift_the_numbers_once_and_the_maximum_twice(network):
    offsets = np.full(13, -1000.0)
    xk.kappamask(*_scene(level="L1C"), level="L1C", offsets=offsets).compute()
    maximum = np.asarray(xk.LEVELS["L1C"]["maximum"])
    numbers = 1000 * np.arange(1, 14)
    expected = ((numbers - 1000) / 65535) / (maximum - 2000 / 65535)
    np.testing.assert_allclose(network.fed[0][0, 0, 0], expected, rtol=1e-5, atol=1e-7)


def test_the_mask_is_the_scene_put_back_together(network):
    # AOT is the network's first band and a 10 m one: make it a pattern, and
    # the stand-in's class 1 must come back in exactly that pattern.
    rows, columns = 1080, 600
    rng = np.random.default_rng(0)
    bright = rng.random((rows, columns)) > 0.5
    threshold = 0.5 * xk.LEVELS["L2A"]["maximum"][0] * 65535
    scene = _scene(rows, columns, fill=np.where(bright, 2 * threshold, 0))
    scene[0]["B02"] = scene[0]["B02"] * 0 + 2000          # only AOT carries the pattern
    mask = xk.kappamask(*scene)
    assert mask.shape == (rows, columns) and mask.dtype == np.uint8
    assert mask.data.numblocks == (3, 2)
    assert (mask.values == bright).all()
    assert len(network.fed) == 6


class _Striped:
    """A network that labels by where a pixel sits in its sub-tile: bands of 64 columns."""

    get_inputs = _Network.get_inputs

    def run(self, _, feed):
        probability = np.zeros(feed["bands"].shape[:3] + (6,), np.float32)
        stripes = np.broadcast_to((np.arange(512) // 64 % 6)[None, None, :, None], probability.shape[:3] + (1,))
        np.put_along_axis(probability, stripes, 1.0, axis=-1)
        return [probability]


def test_a_part_of_a_scene_is_labelled_on_the_scenes_lattice(monkeypatch):
    monkeypatch.setattr(core, "_session", lambda path: _Striped())
    r10, r20, r60 = (grid.assign_coords(y=np.arange(grid.sizes["y"]), x=np.arange(grid.sizes["x"]))
                     for grid in _scene(1500, 1500))
    whole = xk.kappamask(r10, r20, r60).compute()

    part = [grid.isel(y=slice(480 // f, None), x=slice(240 // f, 1260 // f)) for grid, f in ((r10, 1), (r20, 2), (r60, 6))]
    mask = xk.kappamask(*part, corner=(480, 240), scene=(1500, 1500)).compute()
    # Rows: the sub-tiles from 480, 960 and 1440, to the scene's edge. Columns: from 480 alone,
    # as the one from 0 starts before the part and the one from 960 ends after it.
    assert (mask.y[0], mask.y[-1], mask.x[0], mask.x[-1]) == (496, 1499, 496, 975)
    xr.testing.assert_equal(mask, whole.sel(y=mask.y, x=mask.x))
    # Laid out from its own corner, the same part comes out otherwise.
    own = xk.kappamask(*part).compute()
    assert not (own.sel(y=mask.y, x=mask.x) == mask).all()


def test_a_part_must_share_the_60_m_grid_and_hold_a_subtile(network):
    r10, r20, r60 = _scene(600, 600)
    with pytest.raises(ValueError, match="multiple of 6"):
        xk.kappamask(r10, r20, r60, corner=(10, 0))
    with pytest.raises(ValueError, match="no whole sub-tile"):
        xk.kappamask(r10, r20, r60, corner=(60, 60))


def test_selecting_an_area_computes_only_its_subtiles(network):
    mask = xk.kappamask(*_scene(rows=1080, columns=1080))
    mask.isel(y=slice(0, 100), x=slice(600, 700)).compute()
    assert len(network.fed) == 1


def test_lazy_in_lazy_out_and_numpy_in_numpy_out(network):
    assert isinstance(xk.kappamask(*_scene()).data, da.Array)
    assert isinstance(xk.kappamask(*_scene(lazy=False)).data, np.ndarray)


def test_a_time_dimension_is_kept(network):
    scene = [grid.expand_dims(time=np.array(["2022-01-03", "2022-01-08"], "datetime64[ns]")) for grid in _scene()]
    mask = xk.kappamask(*scene)
    assert mask.dims == ("time", "y", "x") and mask.sizes["time"] == 2
    mask.compute()
    assert len(network.fed) == 2


def test_the_mask_says_what_its_numbers_mean(network):
    mask = xk.kappamask(*_scene())
    assert mask.attrs["flag_meanings"].split()[xk.CLEAR] == "clear"
    assert mask.attrs["flag_values"] == [0, 1, 2, 3, 4, 5]


def test_a_missing_band_and_a_foreign_grid_are_refused(network):
    r10, r20, r60 = _scene()
    with pytest.raises(ValueError, match="band B8A is missing from the 20 m"):
        xk.kappamask(r10, r20.drop_vars("B8A"), r60)
    with pytest.raises(ValueError, match="must be one scene's"):
        xk.kappamask(r10, r20.isel(x=slice(0, 200)), r60)
    with pytest.raises(ValueError, match="level must be one of"):
        xk.kappamask(r10, r20, r60, level="L3")


def test_no_network_says_how_to_get_one(tmp_path):
    core._session.cache_clear()
    with pytest.raises(FileNotFoundError, match="convert_weights.py"):
        xk.kappamask(*_scene(), weights=tmp_path / "nothing.onnx").compute()


def _served(tmp_path, monkeypatch, content=b"a network, for the sake of the test"):
    """A folder that stands in for the repository's, with one file in it, and an empty place for the download."""
    import hashlib

    served, cache = tmp_path / "served", tmp_path / "cache"
    served.mkdir()
    (served / "l2a_deeplabv3plus.onnx").write_bytes(content)
    monkeypatch.setenv("XR_KAPPAMASK_WEIGHTS", str(cache))
    monkeypatch.setenv("XR_KAPPAMASK_WEIGHTS_URL", served.as_uri())
    monkeypatch.setitem(core.WEIGHTS_SHA256, "L2A", hashlib.sha256(b"a network, for the sake of the test").hexdigest())
    return cache


def test_the_network_is_downloaded_once_to_where_it_is_looked_for(tmp_path, monkeypatch):
    cache = _served(tmp_path, monkeypatch)
    path = xk.fetch_weights("L2A")
    assert path == xk.weights_path("L2A") == cache / "l2a_deeplabv3plus.onnx"
    assert path.read_bytes() == b"a network, for the sake of the test"
    monkeypatch.setenv("XR_KAPPAMASK_WEIGHTS_URL", (tmp_path / "gone").as_uri())
    assert xk.fetch_weights("L2A") == path                                         # there already: nothing is asked


def test_a_download_that_is_not_the_network_is_not_kept(tmp_path, monkeypatch):
    cache = _served(tmp_path, monkeypatch, content=b"something else")
    with pytest.raises(ValueError, match="sha256"):
        xk.fetch_weights("L2A")
    assert not list(cache.iterdir())


def test_a_failed_download_says_where_the_file_goes(tmp_path, monkeypatch):
    cache = _served(tmp_path, monkeypatch)
    monkeypatch.setenv("XR_KAPPAMASK_WEIGHTS_URL", (tmp_path / "gone").as_uri())
    with pytest.raises(FileNotFoundError, match="download"):
        xk.fetch_weights("L2A")
    assert not list(cache.iterdir())
    with pytest.raises(ValueError, match="level"):
        xk.fetch_weights("L3A")


def test_the_first_mask_fetches_the_network(tmp_path, monkeypatch):
    cache = _served(tmp_path, monkeypatch)
    core._session.cache_clear()
    with pytest.raises(Exception) as caught:                                      # the stand-in is no ONNX file
        xk.kappamask(*_scene()).compute()
    assert not isinstance(caught.value, FileNotFoundError)
    assert (cache / "l2a_deeplabv3plus.onnx").exists()
    core._session.cache_clear()


@pytest.mark.skipif(not xk.weights_path("L2A").exists(), reason="needs the converted network")
def test_the_real_network_labels_every_pixel():
    core._session.cache_clear()
    mask = xk.kappamask(*_scene(lazy=False))
    assert mask.shape == (ONE, ONE) and set(np.unique(mask)) <= set(range(6))
