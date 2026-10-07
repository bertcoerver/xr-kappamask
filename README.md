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
differently when the sub-tiles lie elsewhere. They are laid out from the top-left corner of what you pass: a
whole scene gets upstream's lattice, a cut-out gets its own.

Numpy-backed input is computed right away; dask-backed input returns a lazy result.

## The network

The package runs ONNX files, which it does not ship. Make them once from KappaZeta's Keras weights:

```bash
git clone https://github.com/kappazeta/km_predict
pip install -e ".[convert]"                  # TensorFlow 2.15, so Python 3.11 or older
python tools/convert_weights.py km_predict
```

This builds the network with `km_predict`'s own code, loads the weights `km_predict` downloads
(`model_weights/2022-09-13`), exports them and checks the export against Keras: the same class in every pixel
of a random sub-tile. The files land in `~/.cache/xr-kappamask` (or `$XR_KAPPAMASK_WEIGHTS`), where `kappamask`
looks unless you pass `weights=`. Running needs neither TensorFlow nor `km_predict`. A sub-tile takes about half
a second on a laptop CPU; a whole scene has 529.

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

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Release

```bash
./tag_release.sh patch   # or minor / major
```
