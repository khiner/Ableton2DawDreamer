"""Specialize the Resonators pitch lookup from the portable Set tuning."""

import math
from operator import index

from . import dsp_file


def tuned_source(tuning):
    first = index(tuning["first"])
    pitches = [float(pitch) for pitch in tuning["pitches"]]
    if not pitches or not all(map(math.isfinite, pitches)):
        raise ValueError("invalid Resonators tuning table")
    values = ",".join(map(str, pitches))
    last = len(pitches) - 1
    definition = (
        f"tuningAt(i) = rdtable({len(pitches)}, (waveform{{{values}}}:!,_), int(max(0,min({last},i-({first})))));\n"
        "tunedPitch(i) = tuningAt(floor(i))*(1-frac) + tuningAt(floor(i)+1)*frac "
        "with { frac = i-floor(i); };"
    )
    source = dsp_file("resonators").read_text()
    placeholder = "tunedPitch(index) = index;"
    if placeholder not in source:
        raise ValueError("Resonators DSP lacks its tuning lookup")
    return source.replace(placeholder, definition)
