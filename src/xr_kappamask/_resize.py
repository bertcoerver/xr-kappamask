"""GraphicsMagick's ``Sinc`` resize, in numpy.

KappaMask's pre-processor (cm-vsm) brings the 20 m and 60 m bands of a
sub-tile to 512 pixels with ``Magick::Image::resize`` and the ``SincFilter``
of a 16-bit GraphicsMagick. The network was trained on what that produces, so
this is that filter and not a look-alike: a sinc under a Blackman window, four
source pixels wide on either side (``BlackmanSinc`` in ``magick/resize.c``),
applied down the columns first and then along the rows, each pass rounded to a
16-bit integer.
"""

import threading
from functools import lru_cache

import numpy as np

SUPPORT = 4.0
QUANTUM = 65535

#: One resize at a time. The mask is computed sub-tile by sub-tile from several
#: threads, and numpy's matrix product, called from threads side by side, was
#: seen to return garbage: ``(w @ a) @ w.T`` with numpy 2.5.1 on conda-forge's
#: OpenBLAS 0.3.33 (OpenMP) on Apple silicon, and not with numpy 1.26. BLAS
#: spreads one product over the cores itself, so the lock costs nothing.
_ONE_AT_A_TIME = threading.Lock()


def _blackman_sinc(x: np.ndarray) -> np.ndarray:
    window = 0.42 + 0.5 * np.cos(np.pi * x / SUPPORT) + 0.08 * np.cos(2 * np.pi * x / SUPPORT)
    return window * np.sinc(x)          # np.sinc(x) is sin(pi x) / (pi x)


@lru_cache(maxsize=None)
def weights(n_in: int, n_out: int) -> np.ndarray:
    """The ``(n_out, n_in)`` matrix that resizes one axis from ``n_in`` to ``n_out`` pixels."""
    factor = n_out / n_in
    scale = max(1.0 / factor, 1.0)
    support = scale * SUPPORT
    out = np.zeros((n_out, n_in))
    for x in range(n_out):
        center = (x + 0.5) / factor
        start = int(max(center - support + 0.5, 0))
        stop = int(min(center + support + 0.5, n_in))
        n = np.arange(start, stop)
        weight = _blackman_sinc((n - center + 0.5) / scale)
        out[x, start:stop] = weight / weight.sum()
    return out


def _to_quantum(values: np.ndarray, quantum: int) -> np.ndarray:
    """Clamp to the quantum range and round half up, as ``RoundDoubleToQuantum`` does."""
    return np.floor(np.clip(values, 0, quantum) + 0.5)


def resize(image: np.ndarray, size: int, quantum: int = QUANTUM) -> np.ndarray:
    """``image`` (..., rows, columns) of integers up to ``quantum``, resized to ``size`` x ``size``.

    ``quantum`` is the largest value GraphicsMagick can hold: 65535 in the
    16-bit build cm-vsm needs for Sentinel-2, 255 in an 8-bit one.
    """
    rows, columns = image.shape[-2:]
    if (rows, columns) == (size, size):
        if image.dtype == np.uint16:
            return image
        # Clamped and rounded as a resized band is, where a plain cast would
        # wrap (a negative number becomes a bright one) and truncate.
        return _to_quantum(image.astype(np.float64), quantum).astype(np.uint16)
    with _ONE_AT_A_TIME:
        down = _to_quantum(weights(rows, size) @ image.astype(np.float64), quantum)
        return _to_quantum(down @ weights(columns, size).T, quantum).astype(np.uint16)
