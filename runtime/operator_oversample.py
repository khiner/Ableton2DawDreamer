"""Band-limit and convert an oversampled Operator voice to the project rate."""

import numpy as np


FACTOR = 2
EXTRA_DELAY_FRAMES = 1.125
_RADIUS = 95
_OFFSET = np.arange(-_RADIUS, _RADIUS+1, dtype=np.float64)
_CUTOFF = 0.483 / FACTOR
_KERNEL = 2*_CUTOFF*np.sinc(2*_CUTOFF*(_OFFSET-FACTOR*EXTRA_DELAY_FRAMES))
_KERNEL *= np.kaiser(len(_KERNEL), 9)
_KERNEL /= np.sum(_KERNEL)


def decimate(stereo):
    """Return a contiguous float32 stereo buffer at half the input rate."""
    if stereo.ndim != 2 or stereo.shape[0] != 2:
        raise ValueError("oversampled Operator output must be channels-first stereo")
    # A fractional delay combines the oversampled oscillator's startup
    # phase with the latency measured in Live's antialias output.
    stop = _RADIUS + stereo.shape[1]
    result = [np.convolve(channel, _KERNEL, mode="full")[_RADIUS:stop:FACTOR]
              for channel in stereo]
    return np.ascontiguousarray(result, dtype=np.float32)
