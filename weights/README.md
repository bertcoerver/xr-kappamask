# KappaMask networks, as ONNX

| File | For | Size | sha256 |
|---|---|---|---|
| `l2a_deeplabv3plus.onnx` | Sentinel-2 L2A | 98 MB | `f46621f2383223f505613ccf30651ff7a7c917d76de09ff009d24503afcb1728` |
| `l1c_deeplabv3plus.onnx` | Sentinel-2 L1C | 98 MB | `c80cf10cac051bfe3c94d8c31eca5d4a4d886c0ddea2e2a126d22815fddec34c` |

These are the DeepLabv3+ networks of [KappaMask](https://github.com/kappazeta/km_predict), KappaZeta's cloud
detector for Sentinel-2, made by KappaZeta Ltd with funding of the European Space Agency (contract
4000132124/20/I-DT):

> Domnich, M.; Sünter, I.; Trofimov, H.; Wold, O.; Harun, F.; Kostiukhin, A.; Järveoja, M.; Veske, M.; Tamm, T.;
> Voormansik, K.; Olesk, A.; Boccia, V.; Longepe, N.; Cadau, E.G. KappaMask: AI-Based Cloudmask Processor for
> Sentinel-2. Remote Sens. 2021, 13, 4100. [doi:10.3390/rs13204100](https://doi.org/10.3390/rs13204100)

**What was changed.** KappaZeta publishes the weights as Keras HDF5 files (`model_weights/2022-09-13`, the
default of `km_predict` 2.4). The files here hold the same weights in the same network, converted to ONNX by
`tools/convert_weights.py` of this repository: it builds the network with `km_predict`'s own code, loads the
weights, exports them, and checks the export against Keras (the same class in every pixel of a random sub-tile).
Nothing was retrained or tuned.

**Licence.** Copyright 2021 - 2022 KappaZeta Ltd. `km_predict` is under the Apache License, Version 2.0, and these
files are passed on under the same licence; its text is in `LICENSE` in this folder and beside the files. The rest of this repository
is under the MIT licence in the repository's root.

The files are attached to the release
[`weights-2022-09-13`](https://github.com/bertcoerver/xr-kappamask/releases/tag/weights-2022-09-13) of this
repository. `xr_kappamask` downloads the one it needs from there the first time a mask is computed, and checks it
against the sha256 above.
