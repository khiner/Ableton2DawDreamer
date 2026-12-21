"""Resolve and inspect local samples referenced by a Live Set."""

from itertools import pairwise
from math import isfinite
from pathlib import Path
import struct

from .live_xml import value


SAMPLE_EXTENSIONS = {"WAV": ".wav", "WAVEX": ".wav", "FLAC": ".flac", "OGG": ".ogg", "AIFF": ".aif"}


def sample_info(path, *, aiff=False):
    import soundfile as sf

    try:
        info = sf.info(path)
    except RuntimeError as error:
        raise ValueError(f"unreadable sample {path}: {error}") from error
    if (info.format not in SAMPLE_EXTENSIONS or (info.format == "AIFF" and not aiff)
            or info.channels not in (1, 2) or not info.frames):
        label = "WAV, FLAC, Ogg, or AIFF" if aiff else "WAV, FLAC, or Ogg"
        raise ValueError(f"expected nonempty mono or stereo {label}: {path}")
    return info


def project_root(parent):
    return next((p for p in (parent, *parent.parents) if (p / "Ableton Project Info").is_dir()), parent)


def sample_file(ref, set_path, *, aiff=False):
    if ref is None:
        raise ValueError("missing sample FileRef")
    if (any(value(ref, key, "") for key in ("LivePackId", "LivePackName"))
            or value(ref, "RelativePathType", "0") == "5"):
        raise ValueError("factory sample dependency")
    relative = Path(value(ref, "RelativePath", ""))
    parent = Path(set_path).resolve().parent
    project = project_root(parent)
    paths = [] if relative.is_absolute() else [project / relative, parent / relative]
    absolute = Path(value(ref, "Path", ""))
    if absolute.is_absolute():
        paths.append(absolute)
    path = next((p.resolve() for p in paths if p.is_file()), None)
    if path is None:
        raise ValueError(f"missing sample {relative} ({absolute})")
    return str(path), sample_info(path, aiff=aiff)


def warp_markers(node, label):
    """Both Arrangement and Simpler maps use beat, source seconds pairs."""
    try:
        markers = [[float(m.attrib["BeatTime"]), float(m.attrib["SecTime"])]
                   for m in node.findall("WarpMarkers/WarpMarker")]
    except (KeyError, ValueError) as error:
        raise ValueError(f"invalid {label} time") from error
    if (len(markers) < 2 or any(not isfinite(t) for point in markers for t in point)
            or any(a >= b or x >= y for (a, x), (b, y) in pairwise(markers))):
        raise ValueError(f"{label} requires increasing beat and source time")
    return markers


def snap_points(stream, frames):
    """Read the waveform boundaries shared by Simpler, Beats and Tones."""
    name = Path(stream.name).name
    header = stream.read(6)
    if len(header) != 6 or header[:2] != b"\x06I":
        raise ValueError(f"unrecognized Live sample analysis header: {name}")
    count = struct.unpack_from("<I", header, 2)[0]
    if not 2 <= count <= frames + 1 or Path(stream.name).stat().st_size < 6 + 4 * count:
        raise ValueError(f"invalid sample analysis marker count: {name}")
    points = struct.unpack(f"<{count}I", stream.read(4 * count))
    if points[0] != 0 or points[-1] != frames or any(a >= b for a, b in pairwise(points)):
        raise ValueError(f"{name} requires increasing sample markers from frame 0 to {frames}")
    return points


def warp_analysis(sample, info):
    """Use optional Live 12 analysis only when both tables match this source."""
    try:
        with open(sample + ".asd", "rb") as stream:
            snaps = snap_points(stream, info.frames)
            # Skip the field declarations. Two counted arrays (frames and
            # strengths) precede the serialized user-onset container.
            data = stream.read(4096 + 8 * len(snaps))
    except (OSError, ValueError, struct.error):
        return {}
    tag = b"\x01\x05" + bytes(8) + b"\x0aOnsetEvent"
    end = data.find(tag)
    # The empty edit list and its metadata precede OriginalFileSize.
    size_at = end + len(tag) + 22
    if end < 0 or size_at + 4 > len(data) or struct.unpack_from("<I", data, size_at)[0] != Path(sample).stat().st_size:
        return {}
    for count in range(end // 8):
        start = end - 8 * (count + 1)
        if (struct.unpack_from("<I", data, start)[0] == count
                and struct.unpack_from("<I", data, start + 4 * (count + 1))[0] == count):
            hits = struct.unpack_from(f"<{count}I", data, start + 4)
            if hits and (hits[-1] >= info.frames or any(a >= b for a, b in pairwise(hits))):
                break
            return {"snap_points": [n / info.samplerate for n in snaps],
                    "onsets": [n / info.samplerate for n in hits]}
    return {}
