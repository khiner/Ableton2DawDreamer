"""Runtime resources shared by the installed wheel and generated projects."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def dsp_file(kind):
    if not isinstance(kind, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", kind):
        raise ValueError(f"expected a DSP name, not a path: {kind!r}")
    return ROOT / (kind + ".dsp")
