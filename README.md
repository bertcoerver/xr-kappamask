# xr-kappamask

Lazy, chunked [KappaMask](https://github.com/kappazeta/km_predict) cloud masks for Sentinel-2 scenes in xarray.

KappaMask is KappaZeta's cloud detector for Sentinel-2 L2A and L1C products:

> Domnich, M., Sünter, I., Trofimov, H., Wold, O., Harun, F., Kostiukhin, A., Järveoja, M., Veske, M., Tamm, T.,
> Voormansik, K., Olesk, A., Boccia, V., Longepe, N. & Cadau, E.G. (2021).
> KappaMask: AI-Based Cloudmask Processor for Sentinel-2. *Remote Sensing* 13(20), 4100.
> [doi:10.3390/rs13204100](https://doi.org/10.3390/rs13204100)

Upstream it is three programs: `cm-vsm` (C++) cuts a product into 512-pixel sub-tiles, `km_predict`
(TensorFlow 2.5) runs a DeepLabv3+ network over them, and a mosaic step pastes the results together. This package
is the same computation as one function on xarray objects, with the network run by `onnxruntime`:

- **the same sub-tiles**: 480 pixels apart from the scene's top-left corner, 512 wide, 16 pixels dropped where
  neighbours overlap;
- **the same numbers into the network**: the 20 m and 60 m bands are brought to 10 m with GraphicsMagick's sinc
  filter, reproduced bit for bit in numpy, then scaled as `km_predict` scales them;
- **the same network**: KappaZeta's weights, converted once to ONNX and checked against Keras;
- **lazy**: the mask is a dask array with one block per sub-tile, so selecting an area computes the sub-tiles
  under it and no other.

## Usage

```python
import xr_kappamask as xk

scene = xk.open_safe("S2A_MSIL2A_20220103T074321_N0301_R092_T37MCV_20220103T101536.SAFE")
mask = xk.kappamask(scene.r10, scene.r20, scene.r60, level=scene.level, offsets=scene.offsets)

mask                                           # (y, x) at 10 m, uint8, nothing computed yet
field = mask.sel(x=slice(306000, 328000), y=slice(9933000, 9911000)).compute()
clear = field == xk.CLEAR
```

| value | class | |
|---|---|---|
| 0 | `UNDEFINED` | |
| 1 | `CLEAR` | no cloud, no cloud shadow |
| 2 | `CLOUD_SHADOW` | |
| 3 | `SEMI_TRANSPARENT` | thin cloud the land shows through, cirrus included |
| 4 | `CLOUD` | |
| 5 | `MISSING` | missing or invalid pixels |

`kappamask` takes three datasets, one per pixel size, because that is how a scene comes and how the network was
trained: each band from the file upstream reads it from.

| | 10 m | 20 m | 60 m |
|---|---|---|---|
| `level="L2A"` | `B02 B03 B04 B08 AOT WVP` | `B05 B06 B07 B8A B11 B12` | `B01 B09` |
| `level="L1C"` | `B02 B03 B04 B08` | `B05 B06 B07 B8A B11 B12` | `B01 B09 B10` |

The bands are digital numbers as the product stores them, with dimensions `(y, x)` or `(time, y, x)`. The three
grids must be one scene's: the same top-left corner, 2 and 6 pixels of the first to one of the others.
`open_safe` opens a product folder that way (needs `rioxarray`); any other source works as long as it holds
those bands on those grids.

**Give whole scenes, select afterwards.** The network sees a sub-tile at once, so a pixel can come out
differently when the sub-tiles lie elsewhere: on a lattice half a step off, 2 to 3% of a scene changed between
clear and not clear. They are laid out from the top-left corner of what you pass: a whole scene gets upstream's
lattice, a cut-out gets its own.

**Or give a part and say where it lies.** Reading a whole scene to mask a small area is 14 bands of 110 km. With
`corner`, the part's top-left pixel in the scene, the sub-tiles are the scene's own:

```python
part = dict(x=slice(304800, 314760), y=slice(9928000, 9918040))        # 996 x 996 pixels at 10 m
mask = xk.kappamask(scene.r10.sel(**part), scene.r20.sel(**part), scene.r60.sel(**part),
                    level=scene.level, corner=(7200, 480))             # (row, column), in 10 m pixels
```

The mask then covers what the sub-tiles lying whole within the part keep, and is the whole scene's mask there,
pixel for pixel. Cut the part along the lattice: a start that is a multiple of 480 pixels, and 512 more than a
multiple of 480 long (rounded up to a multiple of 6, for the 60 m grid). `corner` itself must be a multiple
of 6, and `scene` gives the scene's size where it is not 10980 pixels.

Numpy-backed input is computed right away; dask-backed input returns a lazy result.

## The network

The package runs KappaZeta's network as an ONNX file of 98 MB, which is not in the wheel. The first time a mask
is computed, `kappamask` downloads the file for the scene's level from this repository's release
[`weights-2022-09-13`](https://github.com/bertcoerver/xr-kappamask/releases/tag/weights-2022-09-13) into `~/.cache/xr-kappamask` (or `$XR_KAPPAMASK_WEIGHTS`) and checks its sha256; `xr_kappamask.fetch_weights("L2A")`
does the same ahead of time. Pass `weights=` to run a file of your own. A sub-tile takes about half a second on a
laptop CPU; a whole scene has 529.

The files are KappaZeta's weights (`model_weights/2022-09-13`, the default of `km_predict` 2.4), converted once
and passed on under `km_predict`'s Apache-2.0 licence: see [`weights/README.md`](weights/README.md). To make them
yourself:

```bash
git clone https://github.com/kappazeta/km_predict
pip install -e ".[convert]"                  # TensorFlow 2.15, so Python 3.11 or older
python tools/convert_weights.py km_predict
```

This builds the network with `km_predict`'s own code, loads the weights `km_predict` downloads, exports them and
checks the export against Keras: the same class in every pixel of a random sub-tile. Running needs neither
TensorFlow nor `km_predict`.

## Where it follows upstream to the letter, and where not

Followed, oddities included:

- A 60 m band is cut to 85 pixels per sub-tile where 85.33 would be exact, then stretched to 512.
- An offset is added to the digital numbers once and to the band maximum twice: `km_predict`'s data generator
  moves the maximum every time a batch is read, and Keras reads the batch it predicts on a second time.
- `open_safe` takes offsets from `Radiometric_Offset_List`, which only L1C products of processing baseline
  04.00 and later have. An L2A product states its offset as `BOA_ADD_OFFSET`, which upstream does not read, so
  it gets none: the network sees L2A numbers 1000 higher from baseline 04.00 on than before.

Not followed:

- **The scene's right and bottom edge.** The last sub-tiles reach past the scene; here they are filled by
  repeating the last row and column. Upstream is not reproduced there.
- **Class 0 in the output file.** `km_predict`'s GeoTIFF shows `UNDEFINED` as 3, the value of
  `SEMI_TRANSPARENT`; here the mask holds the network's own answer.
- **The area-of-interest option** of `cm-vsm`: select from the lazy mask instead.

Checked against upstream's parts, not against its output: the resize against GraphicsMagick itself (in the
tests, when `gm` is installed), the exported network against Keras. A full `km_predict` run was not available
to compare with.

One resize runs at a time, behind a lock. The mask is computed from several threads, and numpy's matrix product
called from threads side by side was seen to return garbage without a word (`(w @ a) @ w.T`, numpy 2.5.1 on
conda-forge's OpenBLAS 0.3.33 with OpenMP, Apple silicon; not with numpy 1.26). A test compares the two.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Release

```bash
./tag_release.sh patch   # or minor / major
```
