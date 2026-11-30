"""Open a Sentinel-2 product folder (``.SAFE``) as the three band grids KappaMask reads."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from glob import escape, glob
from typing import NamedTuple

import numpy as np
import xarray as xr

from .core import LEVELS, RESOLUTION


class Scene(NamedTuple):
    """One product: its bands per pixel size, lazy, and what :func:`kappamask` needs beside them."""

    r10: xr.Dataset
    r20: xr.Dataset
    r60: xr.Dataset
    level: str
    offsets: np.ndarray
    name: str


def _offsets(metadata: str, n: int) -> np.ndarray:
    """A product's ``Radiometric_Offset_List``, or zeros: what km_predict adds to the digital numbers.

    L1C products of processing baseline 04.00 and later have the list (-1000
    per band). L2A products state theirs as ``BOA_ADD_OFFSET``, which upstream
    does not look for, so an L2A scene gets zeros here too.
    """
    found = ET.parse(metadata).getroot().find(".//Radiometric_Offset_List")
    values = [] if found is None else [int(child.text) for child in found if child.text]
    return np.asarray(values, dtype=np.float64) if values else np.zeros(n)


def open_safe(path: str | os.PathLike, chunks: int = 1024) -> Scene:
    """The bands of the product at ``path``, each from the file upstream reads it from.

    An L2A product keeps a band at several pixel sizes; KappaMask takes
    ``B02``, ``B03``, ``B04``, ``B08``, ``AOT`` and ``WVP`` from ``R10m``,
    ``B05`` to ``B8A``, ``B11`` and ``B12`` from ``R20m``, and ``B01`` and
    ``B09`` from ``R60m``. An L1C product has one file per band.

    Nothing is read but the headers: the bands are dask arrays in blocks of
    ``chunks`` pixels, as digital numbers. Needs rioxarray.
    """
    import rioxarray

    path = str(path).rstrip("/")
    name = os.path.basename(path).removesuffix(".SAFE")
    level = "L2A" if "_MSIL2A_" in name else "L1C"
    bands = LEVELS[level]["bands"]
    grids: dict[int, dict[str, xr.DataArray]] = {10: {}, 20: {}, 60: {}}
    folder = escape(path)  # the product's own name may hold [ or ], which glob would read as a set
    for band in bands:
        resolution = RESOLUTION[band]
        pattern = (f"{folder}/GRANULE/*/IMG_DATA/R{resolution}m/*_{band}_{resolution}m.jp2" if level == "L2A"
                   else f"{folder}/GRANULE/*/IMG_DATA/*_{band}.jp2")
        files = glob(pattern)
        if len(files) != 1:
            raise FileNotFoundError(f"expected one file for band {band} at {pattern}, found {len(files)}")
        grids[resolution][band] = rioxarray.open_rasterio(
            files[0], chunks={"y": chunks, "x": chunks}, mask_and_scale=False,
        ).squeeze("band", drop=True)
    return Scene(
        *(xr.Dataset(grids[r]) for r in (10, 20, 60)),
        level=level, offsets=_offsets(f"{path}/MTD_MSI{level}.xml", len(bands)), name=name,
    )
