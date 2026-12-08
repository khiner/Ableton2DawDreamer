"""Resolve and inspect local samples referenced by a Live Set."""

from pathlib import Path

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
