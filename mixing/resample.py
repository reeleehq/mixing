"""Resampling of float arrays: the one resampler mixing uses.

A leaf (numpy, with scipy imported when a rate actually changes), so both the
media stack (:mod:`mixing.audio`, through ``mixing.audio._pcm``) and the
array-only :mod:`mixing.loudness` share it without the loudness layer importing
the media stack.

Two methods: ``"polyphase"`` (``scipy.signal.resample_poly``, anti-aliased,
the default) and ``"fft"`` (numpy only: the spectrum truncated or zero-padded,
the same arithmetic as ``scipy.signal.resample``). ``"auto"`` takes polyphase
when scipy is installed and falls back to the FFT when it is not, so a
consumer that keeps scipy out of its install (``mixing.loudness`` with the
ffmpeg meter) still resamples. Both give ``ceil(n * target / fs)`` samples.

``_resample_chunks`` is the polyphase one over a stream of chunks, for a file
decoded a piece at a time (:func:`mixing.audio.samples.mono_at`).

>>> import numpy as np
>>> resample(np.zeros((480, 2)), 48000, 16000).shape
(160, 2)
>>> resample(np.zeros((480, 2)), 48000, 16000, method="fft").shape
(160, 2)
"""

from __future__ import annotations

import importlib.util
from math import gcd
from typing import Iterable, Iterator, Literal

import numpy as np

from mixing.util import require_package

__all__ = ["resample", "fft_resample", "ResampleMethod", "RESAMPLE_METHODS"]

ResampleMethod = Literal["auto", "polyphase", "fft"]
RESAMPLE_METHODS: tuple[str, ...] = ("auto", "polyphase", "fft")
"""The ``method=`` values :func:`resample` takes."""

#: ``scipy.signal.resample_poly``'s default filter reaches this many samples to
#: each side, counted at the lower of the two rates.
_POLYPHASE_HALF_TAPS = 10


def _has_scipy() -> bool:
    try:
        return importlib.util.find_spec("scipy") is not None
    except (ImportError, ValueError):
        return False


def resample(
    data: np.ndarray, fs: int, target: int, *, method: ResampleMethod = "auto"
) -> np.ndarray:
    """``data`` (along axis 0) resampled from ``fs`` to ``target`` Hz; returned as
    is when the rates are equal.

    ``method``: ``"polyphase"`` (scipy, anti-aliased), ``"fft"`` (numpy only,
    :func:`fft_resample`), or ``"auto"`` (polyphase when scipy is installed,
    else the FFT).
    """
    if method not in RESAMPLE_METHODS:
        raise ValueError(f"method must be one of {RESAMPLE_METHODS}, got {method!r}")
    if fs == target:
        return data
    if method == "fft" or (method == "auto" and not _has_scipy()):
        return fft_resample(data, fs, target)
    resample_poly = require_package("scipy.signal").resample_poly
    g = gcd(fs, target)
    return resample_poly(data, target // g, fs // g, axis=0)


def _resample_chunks(
    chunks: Iterable[np.ndarray], fs: int, target: int
) -> Iterator[np.ndarray]:
    """``chunks`` (one signal, split along axis 0) resampled from ``fs`` to
    ``target`` Hz, a block at a time: joined, the blocks are
    ``resample(whole, fs, target, method="polyphase")``.

    Each block is resampled with the filter's reach of context on either side,
    and starts where an input and an output sample coincide (every
    ``fs / gcd`` input samples), so the split leaves no trace at the joins.

    Each block carries that context, so chunks should be long beside it (a fraction of
    a second for the usual rates).

    >>> import numpy as np
    >>> x = np.sin(np.arange(3000) / 9)
    >>> blocks = _resample_chunks(np.split(x, [700, 701, 2000]), 48000, 11025)
    >>> np.allclose(np.concatenate(list(blocks)), resample(x, 48000, 11025))
    True
    """
    if fs == target:
        yield from chunks
        return
    g = gcd(fs, target)
    up, down = target // g, fs // g
    reach = -(-_POLYPHASE_HALF_TAPS * max(up, down) // up)
    context = -(-reach // down) * down  # whole periods, to stay on the common grid
    held = None  # the input still needed, from `lead` samples before the next block
    lead = 0
    for chunk in chunks:
        held = chunk if held is None else np.concatenate([held, chunk])
        ready = (len(held) - lead - context) // down * down
        if ready <= 0:
            continue
        end = lead + ready
        block = resample(held[: end + context], fs, target, method="polyphase")
        yield block[lead // down * up : end // down * up]
        kept_from = max(0, end - context)
        held, lead = held[kept_from:].copy(), end - kept_from
    if held is not None:
        yield resample(held, fs, target, method="polyphase")[lead // down * up :]


def fft_resample(data: np.ndarray, fs: int, target: int) -> np.ndarray:
    """``data`` (along axis 0) resampled from ``fs`` to ``target`` Hz with numpy
    alone: the real spectrum truncated (down) or zero-padded (up), as
    ``scipy.signal.resample`` does, to ``ceil(n * target / fs)`` samples.

    It treats the signal as periodic (its ends meet), which polyphase does not;
    for measuring loudness that is immaterial (within 0.2 LU on noise).

    >>> import numpy as np
    >>> t = np.arange(800) / 8000
    >>> y = fft_resample(np.sin(2 * np.pi * 500 * t), 8000, 16000)
    >>> y.shape, bool(np.allclose(y[::2], np.sin(2 * np.pi * 500 * t)))
    ((1600,), True)
    """
    x = np.asarray(data, dtype=np.float64)
    n = x.shape[0]
    g = gcd(fs, target)
    num = -(-n * (target // g) // (fs // g))  # ceil, as resample_poly's length
    if n == 0 or num == 0:
        return np.zeros((num,) + x.shape[1:])
    X = np.fft.rfft(x, axis=0)
    Y = np.zeros((num // 2 + 1,) + x.shape[1:], dtype=X.dtype)
    m = min(num, n)
    keep = m // 2 + 1
    Y[:keep] = X[:keep]
    if m % 2 == 0 and num != n:
        # The kept Nyquist bin of an even length stands for both its halves:
        # doubled when it becomes an interior bin (down), halved when it is
        # split into two (up), as scipy.signal.resample does.
        Y[m // 2] *= 2.0 if num < n else 0.5
    return np.fft.irfft(Y, num, axis=0) * (num / n)
