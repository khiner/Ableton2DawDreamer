"""Read a saved Live 12 Arrangement audio clip."""

from itertools import pairwise
import math

from .grooves import clip_groove
from .live_xml import ArrangementClip, flag, integer, number, require
from .runtime import TIME_TICKS, noise_stream
from .sample_assets import sample_file, warp_analysis, warp_markers


AUDIO_ENVELOPES = {"VolumeModulationTarget": "gain", "TranspositionModulationTarget": "pitch"}


def freeze_clips(events, path, tempo):
    """Live splits a post-insert recording at clip boundaries and effect tails."""
    clips = []
    for event in sorted(map(ArrangementClip, events), key=lambda e: e.bounds):
        append_audio_clip(clips, event, {}, path, tempo, frozen=True)
    if not clips:
        raise ValueError("missing Arrangement freeze audio")
    return clips


def add_warp(clip, result, info, markers, seed):
    mode = number(clip, "WarpMode")
    result["warp_markers"] = markers
    if mode == 0:
        result["preserve"] = (4, 2, 1, .5, .25, .125, None)[integer(clip, "TransientResolution", 6)]
        result["transient_loop"] = ("off", "forward", "alternate")[integer(clip, "TransientLoopMode", 2)]
        result["transient_envelope"] = number(clip, "TransientEnvelope", 0, 100)
    elif mode in (1, 2):
        name = "Tones" if mode == 1 else "Texture"
        result["warp_mode"] = name.lower()
        result["grain_ms"] = number(clip, "Granularity" + name, 1, 500)
        if mode == 2:
            result["fluctuation"] = number(clip, "FluctuationTexture", 0, 100)
            if result["fluctuation"]:
                result["seed"] = noise_stream(str(seed))
    elif mode == 3:
        result["warp_mode"] = "repitch"
    else:
        name = {4: "Complex", 6: "Complex Pro"}.get(mode, "unknown")
        raise ValueError(f"AudioClip/WarpMode = {mode:g} ({name}) requires Beats, Tones, Texture or Re-Pitch")
    # Beats and Tones snap reads to waveform boundaries. Grooves use
    # transient times in every mode, with clip edits taking precedence.
    snaps = mode in (0, 1)
    onsets = mode == 0 or "groove" in result
    analysis = warp_analysis(result["sample"], info) if snaps or onsets else {}
    if snaps and "snap_points" in analysis:
        result["snap_points"] = analysis["snap_points"]
    if not onsets:
        return
    if "onsets" in analysis:
        result["onsets"] = analysis["onsets"]
    edits = clip.findall("Onsets/UserOnsets/*")
    if edits or flag(clip, "Onsets/HasUserOnsets"):
        try:
            times = [float(e.attrib["Time"]) for e in edits if e.tag == "OnsetEvent"]
        except (KeyError, ValueError) as error:
            raise ValueError("invalid AudioClip/Onsets time") from error
        if (len(times) != len(edits) or any(not 0 <= t <= info.duration for t in times)
                or any(b <= a for a, b in pairwise(times))):
            raise ValueError("AudioClip/Onsets requires increasing source times")
        result["onsets"] = times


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


def append_audio_clip(clips, event, envelopes, set_path, tempo, grooves=None, seed=0, *, frozen=False):
    clip, (start, end) = event.node, event.bounds
    require(clip, {"IsSongTempoLeader": "false", "HiQ": "true"})
    pitch = integer(clip, "PitchCoarse", 48, low=-48) + number(clip, "PitchFine", -99, 99) / 100
    if clips and start < clips[-1]["end"] - 1e-9:
        raise ValueError("overlapping AudioClip events")
    previous = clips[-1] if clips and abs(clips[-1]["end"] - start) <= 1e-9 else None
    warped = flag(clip, "IsWarped")
    loop = event.loop
    if loop["loop"] and not warped:
        raise ValueError("AudioClip/Loop/LoopOn requires warp")
    groove = clip_groove(clip, grooves)
    if groove and not warped:
        raise ValueError("AudioClip/GrooveSettings requires a warped Arrangement clip")
    fades = read_fades(clip, start, end, tempo, warped, previous)
    sample, info = sample_file(clip.find("SampleRef/FileRef"), set_path, aiff=True)
    result = dict(sample=sample, start=start, end=end, gain=number(clip, "SampleVolume", 0), **loop, **fades)
    if pitch:
        result["transpose"] = pitch
    if envelopes:
        result["envelopes"] = envelopes
    if warped:
        markers = warp_markers(clip, "AudioClip/WarpMarkers")
        beat, seconds = markers[0]
        # At the recording tempo a frozen track only needs a change of
        # origin. Keep fractional source offsets across splits.
        if frozen and not loop["loop"] and not pitch and all(
                abs((b - beat) * 60 / tempo - (s - seconds)) < 1e-9 for b, s in markers[1:]):
            for key in ("offset", "loop_start", "loop_end"):
                result[key] = seconds + (loop[key] - beat) * 60 / tempo
        else:
            if groove:
                result["groove"] = groove.audio(seed, loop["loop_start"])
            add_warp(clip, result, info, markers, seed)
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
