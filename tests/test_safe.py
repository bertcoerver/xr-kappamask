"""Opening a product folder: the right file per band, the level, the offsets."""

import numpy as np
import pytest

import xr_kappamask as xk

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("rioxarray")


def _write(path, n, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = rasterio.transform.from_origin(300000, 10000000, 10980 / n * 10, 10980 / n * 10)
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="uint16",
                       crs="EPSG:32737", transform=transform) as dst:
        dst.write(np.full((n, n), value, np.uint16), 1)


def _product(tmp_path, level, offsets=""):
    name = f"S2A_MSI{level}_20220103T074321_N0301_R092_T37MCV_20220103T100000"
    safe = tmp_path / f"{name}.SAFE"
    data = safe / "GRANULE" / "L_T37MCV" / "IMG_DATA"
    for i, band in enumerate(xk.LEVELS[level]["bands"]):
        r = xk.RESOLUTION[band]
        n = {10: 12, 20: 6, 60: 2}[r]
        # A GeoTIFF under the product's file name: the reader goes by name, GDAL by content.
        file = data / f"R{r}m" / f"T37MCV_x_{band}_{r}m.jp2" if level == "L2A" else data / f"T37MCV_x_{band}.jp2"
        _write(file, n, i + 1)
    (safe / f"MTD_MSI{level}.xml").write_text(f"<root><General_Info>{offsets}</General_Info></root>")
    return safe, name


def test_an_l2a_product_opens_as_three_grids(tmp_path):
    safe, name = _product(tmp_path, "L2A")
    scene = xk.open_safe(safe)
    assert scene.name == name and scene.level == "L2A"
    assert sorted(scene.r10) == ["AOT", "B02", "B03", "B04", "B08", "WVP"]
    assert sorted(scene.r20) == ["B05", "B06", "B07", "B11", "B12", "B8A"]
    assert sorted(scene.r60) == ["B01", "B09"]
    assert scene.r10.sizes == {"y": 12, "x": 12} and scene.r60.sizes == {"y": 2, "x": 2}
    assert int(scene.r10["AOT"][0, 0]) == 1 and int(scene.r60["B01"][0, 0]) == 2
    # An L2A product states its offset as BOA_ADD_OFFSET, which upstream does not read.
    assert (scene.offsets == 0).all() and scene.offsets.size == 14


def test_an_l1c_product_brings_its_radiometric_offsets(tmp_path):
    listed = "".join(f'<RADIO_ADD_OFFSET band_id="{i}">-1000</RADIO_ADD_OFFSET>' for i in range(13))
    safe, _ = _product(tmp_path, "L1C", f"<Radiometric_Offset_List>{listed}</Radiometric_Offset_List>")
    scene = xk.open_safe(safe)
    assert scene.level == "L1C" and "B10" in scene.r60
    assert (scene.offsets == -1000).all() and scene.offsets.size == 13


def test_a_band_without_a_file_is_reported(tmp_path):
    safe, _ = _product(tmp_path, "L2A")
    next(safe.glob("GRANULE/*/IMG_DATA/R20m/*_B8A_20m.jp2")).unlink()
    with pytest.raises(FileNotFoundError, match="band B8A"):
        xk.open_safe(safe)
