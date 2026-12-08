"""sfizz 1.2.3 VST3 component state, independent of Ableton and DawDreamer."""

from dataclasses import dataclass
import math
import os
import struct

RELEASE = "1.2.3"
STEREO_CLASS_ID = "E8FAB71815ED46E38B5983101E12993F"
MULTI_CLASS_ID = "C9DA927443794873A900ED81D1946115"
STATE_FORMAT = "sfizz-vst3-component"
_MAX_PATH_BYTES = 1 << 18
MAX_COMPONENT_BYTES = 2 * _MAX_PATH_BYTES + 6 * 512 + 128


@dataclass(frozen=True)
class Component:
    version: int
    sfz_path: str
    scala_path: str
    live_quality: tuple[int, int]
    offline_quality: tuple[int, int]


def _read_component(data):
    # sfizz-ui 1.2.3, SfizzVstState.cpp and the SDK's FStreamer wire format.
    if len(data) > MAX_COMPONENT_BYTES:
        raise ValueError("oversized sfizz component state")
    offset = 0

    def read(fmt):
        nonlocal offset
        end = offset + struct.calcsize("<" + fmt)
        if end > len(data):
            raise ValueError("truncated sfizz component state")
        fields = struct.unpack_from("<" + fmt, data, offset)
        offset = end
        return fields

    def path():
        nonlocal offset
        start = offset
        size, = read("I")
        end = offset + size
        if not 1 <= size <= _MAX_PATH_BYTES or end > len(data):
            raise ValueError("invalid sfizz state path size")
        raw = data[offset:end]
        offset = end
        if not raw.endswith(b"\0") or b"\0" in raw[:-1]:
            raise ValueError("invalid sfizz state path terminator")
        try:
            return raw[:-1].decode("utf-8"), (start, end)
        except UnicodeDecodeError as error:
            raise ValueError("invalid UTF-8 in sfizz state path") from error

    version, = read("Q")
    if version > 5:
        raise ValueError(f"unsupported sfizz component state version {version}")
    sfz, sfz_span = path()
    volume, voices, oversampling, preload = read("fiii")
    if not math.isfinite(volume) or not (1 <= voices <= 256 and 0 <= oversampling <= 4 and 0 <= preload <= 65536):
        raise ValueError("invalid sfizz volume, polyphony, oversampling or preload state")
    scala, scala_span = "", None
    if version >= 1:
        scala, scala_span = path()
        root, frequency, stretch = read("iff")
        if not (0 <= root <= 127 and math.isfinite(frequency) and frequency > 0 and math.isfinite(stretch)):
            raise ValueError("invalid sfizz tuning state")
    live_quality = read("ii") if version >= 3 else (2, 1)
    offline_quality = (10, 3)
    if version >= 5:
        sample_quality, oscillator_quality, sustain = read("iih")
        offline_quality = (sample_quality, oscillator_quality)
        if sustain not in (0, 1):
            raise ValueError("invalid sfizz sustain state")
    if version >= 4:
        keyswitch, = read("i")
        if not -1 <= keyswitch <= 127:
            raise ValueError("invalid sfizz keyswitch state")
    if version >= 2:
        count, = read("I")
        if count > 512:
            raise ValueError("unsupported sfizz controller count")
        seen = set()
        for _ in range(count):
            controller, value = read("Hf")
            if controller >= 512 or controller in seen or not 0 <= value <= 1:
                raise ValueError("invalid sfizz controller state")
            seen.add(controller)
    if offset != len(data):
        raise ValueError("unexpected trailing bytes in sfizz component state")
    return Component(version, sfz, scala, live_quality, offline_quality), sfz_span, scala_span


def parse_component(data):
    """Read paths and quality settings from raw sfizz component versions 0–5.

    An unsaved path is the empty string, including Scala in version 0.
    Malformed or unsupported component state raises ValueError.
    """
    return _read_component(bytes(data))[0]


def _encode_path(path):
    raw = os.fspath(path).encode("utf-8") + b"\0"
    if b"\0" in raw[:-1] or len(raw) > _MAX_PATH_BYTES:
        raise ValueError("invalid replacement sfizz path")
    return struct.pack("<I", len(raw)) + raw


def repath_component(data, sfz_path, scala_path=None):
    """Change only the length-prefixed path fields, retaining all other bytes.

    None retains the existing Scala path; an empty string clears it. Version 0
    cannot carry a Scala path and is never silently upgraded.
    """
    data = bytes(data)
    _, (start, end), scala_span = _read_component(data)
    if scala_span and scala_path is not None:
        left, right = scala_span
        data = data[:left] + _encode_path(scala_path) + data[right:]
    elif scala_path is not None and os.fspath(scala_path):
        raise ValueError("sfizz component state version 0 has no Scala path")
    return data[:start] + _encode_path(sfz_path) + data[end:]


def vst3_preset(component):
    """Wrap one verified component chunk as a stereo sfizz VST3 preset."""
    parse_component(component)
    # The VST3 SDK preset header is 48 bytes. This plugin has no separate
    # controller state, so the chunk directory has exactly one Comp entry.
    header = struct.pack("<4sI32sQ", b"VST3", 1, STEREO_CLASS_ID.encode("ascii"), 48 + len(component))
    directory = struct.pack("<4sI4sQQ", b"List", 1, b"Comp", 48, len(component))
    return header + component + directory
