"""KappaMask over the three band grids of a Sentinel-2 scene, sub-tile by sub-tile.

KappaMask (KappaZeta, https://github.com/kappazeta/km_predict) is a
DeepLabv3+ network that labels 512 x 512 pixel sub-tiles of a scene at 10 m.
Upstream runs in three programs: cm-vsm cuts the product into sub-tiles and
writes each as a NetCDF file, km_predict feeds those to the network and writes
a PNG per sub-tile, and a mosaic step pastes the PNGs back together. This
module is the same computation as one lazy array:

- the sub-tiles lie on the lattice upstream uses, 480 pixels apart from the
  scene's top-left corner, each 512 wide, so neighbours share 32 pixels;
- the 20 m and 60 m bands of a sub-tile are brought to 512 pixels with
  GraphicsMagick's sinc filter (:mod:`xr_kappamask._resize`), a 60 m band
  from 85 pixels as upstream cuts it;
- a band is its digital number over 65535, divided by the maximum the network
  was trained with;
- of every prediction the outer 16 pixels are dropped where a neighbour
  covers them.

The result is a dask array with one block per sub-tile, so selecting an area
computes the sub-tiles under it and no other.

A part of a scene can be labelled on the scene's own lattice too, when it says
where in the scene it lies: see ``corner`` of :func:`kappamask`.
"""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import dask
import dask.array as da
import numpy as np
import xarray as xr

from ._resize import QUANTUM, resize

#: Sub-tile geometry, in 10 m pixels: km_predict's ``tile_size`` and ``overlapping`` (0.0625).
TILE = 512
OVERLAP = 32
STEP = TILE - OVERLAP
CROP = OVERLAP // 2

#: What the network's six outputs mean; the mask holds the index of the largest.
UNDEFINED, CLEAR, CLOUD_SHADOW, SEMI_TRANSPARENT, CLOUD, MISSING = range(6)
CLASSES = ("undefined", "clear", "cloud_shadow", "semi_transparent_cloud", "cloud", "missing")

#: Pixel size of each band as upstream reads it: its file in R10m, R20m or R60m.
RESOLUTION = {
    "AOT": 10, "B02": 10, "B03": 10, "B04": 10, "B08": 10, "WVP": 10,
    "B05": 20, "B06": 20, "B07": 20, "B8A": 20, "B11": 20, "B12": 20,
    "B01": 60, "B09": 60, "B10": 60,
}

#: Per product level: the bands in the order the network takes them, and the
#: value each is divided by (``max_v`` of km_predict's data generator for the
#: DeepLabv3+ weights; its ``min_v`` is zero throughout).
LEVELS = {
    "L2A": {
        "bands": ("AOT", "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12", "WVP"),
        "maximum": (0.010711833834648132, 0.32552072405815125, 0.3022507131099701, 0.28221559524536133,
                    0.2690470814704895, 0.27560845017433167, 0.2571450471878052, 0.2557412087917328,
                    0.2529335618019104, 0.2544899582862854, 0.2657511234283447, 0.2381628155708313,
                    0.2401922643184662, 0.14035248756408691),
    },
    "L1C": {
        "bands": ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"),
        "maximum": (0.2065003365278244, 0.3510643243789673, 0.3327534794807434, 0.3624475598335266,
                    0.29547569155693054, 0.29562827944755554, 0.29103532433509827, 0.3791866898536682,
                    0.2850232720375061, 0.18451209366321564, 0.0799115002155304, 0.24786755442619324,
                    0.24827954173088074),
    },
}


def weights_path(level: str) -> Path:
    """Where the network for ``level`` is looked for when no path is given.

    ``$XR_KAPPAMASK_WEIGHTS`` if set, else ``~/.cache/xr-kappamask``; the file is
    ``l2a_deeplabv3plus.onnx`` or ``l1c_deeplabv3plus.onnx``, as
    ``tools/convert_weights.py`` writes them and :func:`fetch_weights` downloads them.
    """
    folder = os.environ.get("XR_KAPPAMASK_WEIGHTS", Path.home() / ".cache" / "xr-kappamask")
    return Path(folder) / f"{level.lower()}_deeplabv3plus.onnx"


#: Where the networks are downloaded from: the release of this package's
#: repository that holds KappaZeta's weights of 2022-09-13 converted to ONNX
#: (see ``weights/README.md`` there). ``$XR_KAPPAMASK_WEIGHTS_URL`` names
#: another folder with the same files (a mirror, a ``file://`` folder).
WEIGHTS_URL = "https://github.com/bertcoerver/xr-kappamask/releases/download/weights-2022-09-13"

#: The sha256 of each network: a download that does not match is not kept.
WEIGHTS_SHA256 = {
    "L2A": "f46621f2383223f505613ccf30651ff7a7c917d76de09ff009d24503afcb1728",
    "L1C": "c80cf10cac051bfe3c94d8c31eca5d4a4d886c0ddea2e2a126d22815fddec34c",
}


def fetch_weights(level: str) -> Path:
    """The network for ``level`` at :func:`weights_path`, downloaded when it is not there yet (98 MB).

    The download is written beside its place and moved there once its sha256
    is right, so a broken or interrupted one leaves nothing that would be
    read as a network. A file that is already there is not checked: it may be
    one of your own making (``tools/convert_weights.py``).
    """
    if level not in WEIGHTS_SHA256:
        raise ValueError(f"no KappaMask network for level {level!r}; one of {sorted(WEIGHTS_SHA256)}")
    path = weights_path(level)
    if path.exists():
        return path
    url = f"{os.environ.get('XR_KAPPAMASK_WEIGHTS_URL', WEIGHTS_URL).rstrip('/')}/{path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.partial")
    digest = hashlib.sha256()
    try:
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
                while block := response.read(1 << 20):
                    out.write(block)
                    digest.update(block)
        except OSError as error:
            raise FileNotFoundError(
                f"no KappaMask network at {path}, and the download of {url} failed ({error}). Put the file "
                "there yourself, or pass its path as `weights`."
            ) from error
        if digest.hexdigest() != WEIGHTS_SHA256[level]:
            raise ValueError(
                f"the download of {url} is not the {level} network: sha256 {digest.hexdigest()}, "
                f"expected {WEIGHTS_SHA256[level]}. Nothing was kept."
            )
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()
    return path


#: One thread at a time asks for the network. ``lru_cache`` does not hold its
#: callers back while the first one loads, so the threads that start a mask
#: together would each load it (98 MB a copy) and all but one be thrown away.
_LOADING = threading.Lock()


@lru_cache(maxsize=4)
def _session(path: str):
    """One network per file and process; its ``run`` is safe to call from several threads.

    Without onnxruntime's CPU memory arena. The arena never gives memory back
    and grows by doubling, so with runs from several threads it holds about
    0.45 GB per concurrent run for the life of the process, and more after
    every extension; with plain allocation a run holds about 0.2 GB while it
    runs and nothing after, at the same speed (measured, 22 October 2026,
    eight and sixteen runs at once of the L2A network on 512 x 512 sub-tiles).
    """
    import onnxruntime

    # The default place, with nothing there yet: the first mask of this machine. Its caller holds
    # ``_LOADING``, so one thread downloads and the others wait for it.
    for level in WEIGHTS_SHA256:
        if not os.path.exists(path) and Path(path) == weights_path(level):
            fetch_weights(level)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no KappaMask network at {path}. Leave `weights` out to have it downloaded "
            "(xr_kappamask.fetch_weights), or make one with tools/convert_weights.py."
        )
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def subtiles(size: int) -> list[tuple[int, int, int]]:
    """The sub-tiles along one axis of ``size`` 10 m pixels, as ``(start, keep_from, keep_to)``.

    A sub-tile reads pixels ``start`` to ``start + 512``; of its prediction the
    mask keeps ``keep_from`` to ``keep_to``. Neighbours give up 16 pixels each
    where they overlap; the first and the last keep their outer edge.
    """
    out = []
    p = 0
    while True:
        start = STEP * p
        keep_from = 0 if p == 0 else start + CROP
        if keep_from >= size:
            break
        last = start + TILE - CROP >= size
        out.append((start, keep_from, size if last else start + TILE - CROP))
        if last:
            break
        p += 1
    return out


def _window(start: int, resolution: int) -> slice:
    """The pixels of a band at ``resolution`` under the sub-tile at ``start`` (10 m pixels).

    As cm-vsm computes them: 512 at 10 m, 256 at 20 m, and 85 at 60 m, where
    the 32 pixels of overlap come to 5.33 and are cut to 5.
    """
    f = resolution // 10
    first = STEP * (start // STEP) // f
    return slice(first, first + STEP // f + OVERLAP // f)


def _whole(size: int, corner: int, scene: int) -> list[tuple[int, int, int]]:
    """The scene's sub-tiles along one axis that ``size`` pixels from ``corner`` hold whole."""
    return [(start, keep_from, keep_to) for start, keep_from, keep_to in subtiles(scene)
            if corner <= start and min(start + TILE, scene) <= corner + size]


def _pad(block: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """``block`` (band, y, x) grown to ``rows`` x ``columns`` by repeating its last row and column."""
    short = ((0, 0), (0, rows - block.shape[1]), (0, columns - block.shape[2]))
    return block if not any(n for _, n in short) else np.pad(block, short, mode="edge")


def _predict(blocks: Sequence[np.ndarray], order: Sequence[int], scale: np.ndarray, shift: np.ndarray,
             path: str, keep: tuple[slice, slice]) -> np.ndarray:
    """The classes of one sub-tile, from its windows at 10, 20 and 60 m, cut to what the mask keeps."""
    full = []
    for block, resolution in zip(blocks, (10, 20, 60)):
        n = _window(0, resolution).stop
        full.append(resize(_pad(np.asarray(block), n, n), TILE))
    bands = np.concatenate(full)[list(order)].astype(np.float64)
    features = np.clip((bands / QUANTUM + shift[:, None, None]) / scale[:, None, None], 0, None)
    with _LOADING:
        session = _session(path)
    probability = session.run(None, {session.get_inputs()[0].name: np.moveaxis(features, 0, -1)[None].astype(np.float32)})[0]
    return probability[0].argmax(axis=-1).astype(np.uint8)[keep]


def _mask(arrays: Mapping[int, da.Array | np.ndarray], order, scale, shift, path,
          corner: tuple[int, int], scene: tuple[int, int]) -> da.Array:
    """The mask of one scene, or of the sub-tiles a part of it holds whole, a block per sub-tile."""
    rows, columns = arrays[10].shape[-2:]
    predict = dask.delayed(_predict, pure=True)

    def window(start, resolution, axis):
        # In the pixels of the arrays, which start at `corner` of the scene.
        w, offset = _window(start, resolution), corner[axis] // (resolution // 10)
        return slice(w.start - offset, w.stop - offset)

    grid = []
    for y0, y_from, y_to in _whole(rows, corner[0], scene[0]):
        row = []
        for x0, x_from, x_to in _whole(columns, corner[1], scene[1]):
            blocks = [arrays[r][:, window(y0, r, 0), window(x0, r, 1)] for r in (10, 20, 60)]
            keep = (slice(y_from - y0, y_to - y0), slice(x_from - x0, x_to - x0))
            row.append(da.from_delayed(predict(blocks, order, scale, shift, path, keep),
                                       shape=(y_to - y_from, x_to - x_from), dtype=np.uint8))
        grid.append(row)
    return da.block(grid)


def kappamask(
    r10: xr.Dataset,
    r20: xr.Dataset,
    r60: xr.Dataset,
    *,
    level: str = "L2A",
    offsets: Sequence[float] | None = None,
    weights: str | os.PathLike | None = None,
    corner: tuple[int, int] | None = None,
    scene: tuple[int, int] = (10980, 10980),
) -> xr.DataArray:
    """KappaMask's classes for a Sentinel-2 scene, at 10 m.

    ``r10``, ``r20`` and ``r60`` hold the scene's bands at 10, 20 and 60 m as
    variables named ``B02``, ``B8A``, ``AOT``, ..., each band on the grid its
    file in the product has (:data:`RESOLUTION`), as digital numbers. Their
    dimensions are ``(y, x)`` or ``(time, y, x)``, and the three grids are one
    scene's: the same top-left corner, 2 and 6 pixels of ``r10`` to one of
    ``r20`` and ``r60``. :func:`xr_kappamask.open_safe` opens a product this way.

    ``level`` is ``"L2A"`` or ``"L1C"``: which network, and which bands
    (:data:`LEVELS`).

    ``offsets`` is added to the digital numbers, one per band in the network's
    order; upstream takes it from a product's ``Radiometric_Offset_List``, which
    only L1C products of baseline 04.00 and later have (-1000). None is zero.

    ``weights`` is the network's ONNX file; None looks where
    :func:`weights_path` says.

    Returns the index of the most probable class per pixel (:data:`CLASSES`),
    ``uint8``, on ``r10``'s grid. Lazy when the bands are dask arrays, one block
    per sub-tile; computed right away when they are in memory.

    The sub-tiles are laid out from the top-left corner of the grids. The
    network sees a whole sub-tile at once, so the same pixel can come out
    differently on another lattice: give whole scenes to get upstream's, and
    select the area afterwards.

    Or give a part of a scene and say where it lies: ``corner`` is the
    ``(row, column)`` of the grids' top-left pixel in the scene, in 10 m pixels,
    a multiple of 6 so that the three grids share it, and ``scene`` the scene's
    size in 10 m pixels. The sub-tiles are then the scene's own, and the mask
    covers what the sub-tiles lying whole within the part keep: up to 512
    pixels less than the part on each side, so cut the part generously.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}, not {level!r}")
    names = LEVELS[level]["bands"]
    grids = {10: r10, 20: r20, 60: r60}
    for name in names:
        if name not in grids[RESOLUTION[name]]:
            raise ValueError(f"band {name} is missing from the {RESOLUTION[name]} m dataset")
    rows, columns = r10.sizes["y"], r10.sizes["x"]
    if corner is None:
        corner, scene = (0, 0), (rows, columns)
    elif any(c % 6 for c in corner):
        raise ValueError(f"corner must be a multiple of 6 pixels both ways, for the 60 m grid to share it: {corner}")
    kept = [_whole(n, c, m) for n, c, m in zip((rows, columns), corner, scene)]
    if not all(kept):
        raise ValueError(
            f"{rows} x {columns} pixels from {corner} hold no whole sub-tile of a scene of "
            f"{scene[0]} x {scene[1]}: they start every {STEP} pixels and are {TILE} wide"
        )
    for resolution in (20, 60):
        f = resolution // 10
        expected = (-(-rows // f), -(-columns // f))
        found = (grids[resolution].sizes["y"], grids[resolution].sizes["x"])
        if found != expected:
            raise ValueError(
                f"the {resolution} m grid is {found[0]} x {found[1]} pixels, and {rows} x {columns} "
                f"at 10 m takes {expected[0]} x {expected[1]}: the three grids must be one scene's"
            )

    # Bands stacked per grid, and where each band of the network sits in the three stacks on end.
    per_grid = {r: [n for n in names if RESOLUTION[n] == r] for r in (10, 20, 60)}
    stacked = [n for r in (10, 20, 60) for n in per_grid[r]]
    order = tuple(stacked.index(n) for n in names)
    offsets = np.zeros(len(names)) if offsets is None else np.asarray(offsets, dtype=np.float64)
    if offsets.shape != (len(names),):
        raise ValueError(f"offsets must hold one value per band of {level}: {len(names)}, not {offsets.size}")
    # km_predict adds the offset to the digital numbers and, twice, to the
    # maximum: its data generator moves the maximum each time a batch is read,
    # and Keras reads the batch it predicts on a second time.
    shift = offsets / QUANTUM
    scale = np.asarray(LEVELS[level]["maximum"]) + 2 * shift
    path = str(weights_path(level) if weights is None else weights)

    lazy = any(isinstance(grids[r][n].data, da.Array) for r in grids for n in per_grid[r])
    times = r10.sizes.get("time")
    masks = []
    for t in range(times or 1):
        arrays = {}
        for r in (10, 20, 60):
            grid = grids[r] if times is None else grids[r].isel(time=t)
            arrays[r] = da.stack([da.asarray(grid[n].transpose("y", "x").data) for n in per_grid[r]])
        masks.append(_mask(arrays, order, scale, shift, path, corner, scene))
    data = masks[0] if times is None else da.stack(masks)

    # What the sub-tiles keep: all of a whole scene, less of a part of one.
    covered = r10.isel({dim: slice(tiles[0][1] - c, tiles[-1][2] - c)
                        for dim, tiles, c in zip(("y", "x"), kept, corner)})
    coords = {k: covered.coords[k] for k in ("time", "y", "x", "spatial_ref") if k in covered.coords}
    out = xr.DataArray(
        data, dims=("y", "x") if times is None else ("time", "y", "x"), coords=coords, name="kappamask",
        attrs={"long_name": "KappaMask classification", "flag_values": list(range(len(CLASSES))),
               "flag_meanings": " ".join(CLASSES), "level": level},
    )
    return out if lazy else out.compute()
