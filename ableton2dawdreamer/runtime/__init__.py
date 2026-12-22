"""Runtime resources shared by the installed wheel and generated projects."""

import math
from pathlib import Path
import re
from zlib import crc32

from .parameters import patch_bounds

ROOT = Path(__file__).resolve().parent

# Live's fixed-point clock applies to both clip seconds and Arrangement beats.
TIME_TICKS = 3_843_840


def timeline_frame(beat, frames_per_beat):
    # A boundary takes effect at the first sample on or after its beat.
    return math.ceil(round(beat * frames_per_beat, 8))


def noise_stream(name):
    """Stable per-processor seed exactly representable in a Faust float."""
    return crc32(name.encode()) & 0x7fffff


def dsp_file(kind):
    if not isinstance(kind, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", kind):
        raise ValueError(f"expected a DSP name, not a path: {kind!r}")
    return ROOT / (kind + ".dsp")


def patch_source(kind, controls, automation=(), extra=()):
    """Bind saved knobs as Faust constants, keeping only automated controls live."""
    pattern = r"([a-zA-Z]+)([1-4]?)" if kind == "analog" else r"([a-zA-Z]+)([12]*)"
    definitions = []
    for key, value in controls.items():
        match = re.fullmatch(pattern, key)
        if not match or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"invalid {kind} control {key}")
        name, indices = match.groups()
        if key in automation:
            low, high = patch_bounds(kind, name)
            value = f'hslider("{key}",{value},{low},{high},.0001)'
        args = f"({','.join(indices)})" if indices else ""
        definitions.append(f"{name}{args} = {value};")
    definitions.extend(extra)
    return "p = environment {\n" + "\n".join(definitions) + "\n};\n" + dsp_file(kind).read_text()
