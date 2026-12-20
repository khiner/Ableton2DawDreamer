"""Read a saved Live 12 Arrangement audio clip."""

import math

from .live_xml import ArrangementClip, flag, integer, number, require
from .runtime import TIME_TICKS
from .sample_assets import sample_file


AUDIO_ENVELOPES = {"VolumeModulationTarget": "gain", "TranspositionModulationTarget": "pitch"}


def freeze_clips(events, path, tempo):
    """Live splits a post-insert recording at clip boundaries and effect tails."""
    clips = []
    for event in sorted(map(ArrangementClip, events), key=lambda e: e.bounds):
        append_audio_clip(clips, event, {}, path, tempo)
    if not clips:
        raise ValueError("missing Arrangement freeze audio")
    # At the recorded tempo these markers are a change of origin. Read the
    # recording directly, preserving fractional frame offsets across splits.
    for clip in clips:
        markers = clip.get("warp_markers")
        if not markers or clip["loop"] or clip.get("transpose"):
            continue
        beat, seconds = markers[0]
        if all(abs((b - beat) * 60 / tempo - (s - seconds)) < 1e-9 for b, s in markers[1:]):
            for key in ("offset", "loop_start", "loop_end"):
                clip[key] = seconds + (clip[key] - beat) * 60 / tempo
            del clip["warp_markers"]
    return clips


def warp_markers(clip):
    mode = number(clip, "WarpMode")
    if mode != 0:
        modes = {1: "Tones", 2: "Texture", 3: "Re-Pitch", 4: "Complex", 6: "Complex Pro"}
        name = modes.get(mode)
        label = f"{mode:g} ({name})" if name else f"{mode:g}"
        raise ValueError(f"AudioClip/WarpMode = {label} (requires stock Beats)")
    require(clip, {"TransientResolution": 6, "TransientLoopMode": 2, "TransientEnvelope": 100})
    if flag(clip, "Onsets/HasUserOnsets") or clip.find("Onsets/UserOnsets/*") is not None:
        raise ValueError("AudioClip/Onsets has custom transients")
    try:
        markers = [[float(marker.get("BeatTime", "nan")), float(marker.get("SecTime", "nan"))]
                   for marker in clip.findall("WarpMarkers/WarpMarker")]
    except ValueError as error:
        raise ValueError("invalid AudioClip/WarpMarkers time") from error
    if (len(markers) < 2 or any(not math.isfinite(value) for point in markers for value in point)
            or any(b <= a or y <= x for (a, x), (b, y) in zip(markers, markers[1:]))):
        raise ValueError("AudioClip/WarpMarkers requires increasing beat and source time")
    return markers


def read_fades(clip, start, end, tempo, warped, preceding):
    fades = clip.find("Fades")
    if fades is None:
        raise ValueError("missing AudioClip/Fades")
    edges = {"In": "fade_in", "Out": "fade_out"}
    lengths = {key: number(fades, f"Fade{edge}Length", 0) for edge, key in edges.items()}
    beats_per_unit = 1 if warped else tempo / 60
    available = end - start - sum(lengths.values()) * beats_per_unit
    if available < -1e-9:
        raise ValueError("AudioClip/Fades exceed the clip duration")
    # Unwarped lengths snap first in seconds, then again in beats.
    result = {key: round(round(length * TIME_TICKS) * beats_per_unit) / TIME_TICKS
              for key, length in lengths.items()}
    for edge, key in edges.items():
        shape = [number(fades, f"Fade{edge}Curve{axis}", -1, 1) for axis in ("Skew", "Slope")]
        if any(shape):
            result[key + "_shape"] = shape
    crossfade = integer(fades, "CrossfadeInState", 1)
    defaults = [key for edge, key in edges.items()
                if (edge != "In" or not crossfade) and not result[key] and flag(fades, f"IsDefaultFade{edge}")]
    if defaults and (default_length := min(.004 * tempo / 60, max(0, available) / len(defaults))):
        for key in defaults:
            result[key] = default_length
            result["default_" + key] = True
    if crossfade:
        if preceding is None or preceding["fade_out"] <= 0 or result["fade_in"] > 0:
            raise ValueError("AudioClip/Fades/CrossfadeInState requires a preceding clip fade-out")
        result["crossfade_in"] = preceding["fade_out"]
    return result


def append_audio_clip(clips, event, envelopes, set_path, tempo):
    clip, (start, end) = event.node, event.bounds
    require(clip, {"GrooveSettings/GrooveId": -1, "IsSongTempoLeader": "false", "HiQ": "true"})
    pitch = integer(clip, "PitchCoarse", 48, low=-48) + number(clip, "PitchFine", -99, 99) / 100
    previous = clips[-1] if clips else None
    if previous is not None:
        if start < previous["end"] - 1e-9:
            raise ValueError("overlapping AudioClip events")
        if not math.isclose(previous["end"], start, rel_tol=0, abs_tol=1e-9):
            previous = None
    warped = flag(clip, "IsWarped")
    loop = event.loop
    if loop["loop"] and not warped:
        raise ValueError("AudioClip/Loop/LoopOn requires warp")
    markers = warp_markers(clip) if warped else None
    fades = read_fades(clip, start, end, tempo, warped, previous)
    sample, _ = sample_file(clip.find("SampleRef/FileRef"), set_path, aiff=True)
    result = dict(sample=sample, start=start, end=end, gain=number(clip, "SampleVolume", 0), **loop, **fades)
    if pitch:
        result["transpose"] = pitch
    if envelopes:
        result["envelopes"] = envelopes
    if markers is not None:
        result["warp_markers"] = markers
    if previous is not None:
        _suppress_split_fades(previous, result, tempo)
    clips.append(result)


def _suppress_split_fades(left, right, tempo):
    """A contiguous split of plain audio plays through its automatic fade edges."""
    if (left["sample"] != right["sample"] or left["gain"] != right["gain"]
            or left.get("transpose") != right.get("transpose")
            or "warp_markers" in left or "warp_markers" in right or "crossfade_in" in right):
        return
    speed = 2 ** (left.get("transpose", 0) / 12)
    split_offset = left["offset"] + (left["end"] - left["start"]) * 60 / tempo * speed
    if not math.isclose(split_offset, right["offset"], rel_tol=0, abs_tol=1e-9):
        return
    for data, key in ((left, "fade_out"), (right, "fade_in")):
        if data.pop("default_" + key, False):
            data[key] = 0.0
