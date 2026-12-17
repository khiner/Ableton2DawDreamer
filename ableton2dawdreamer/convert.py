"""Convert a limited Ableton Live 12 Arrangement to a standalone DawDreamer project."""

import argparse
from contextlib import contextmanager
from collections import defaultdict
from itertools import count
import gzip
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
from random import Random
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

from . import macros, modulators, racks, resonators
from .runtime.racks import instruments as rack_instruments, post_fx, strips as rack_strips
from .audio_clips import append_audio_clip
from .audio_effects import AUTOMATION as DEVICE_AUTOMATION, parse_effect
from .fx_delaylimit import filter_delay_automation
from .grooves import groove_pool
from .live_xml import (automation_point, clip_bounds, clip_envelopes, enabled_notes, fixed_tempo, integer, loop_settings,
                       midi_sidechain, number, sidechain_track, value)
from .runtime.instruments import validate_instrument_notes
from .runtime.midi import CLIP_CONTROLLERS, PITCH_BEND, UnboundedNoteEcho, retrigger
from .runtime.parameters import TENSION_KNOBS, envelope_value
from .runtime.physical import STRIKE_CONTROLLERS
from .runtime.routing import routing_plan
from .instruments import ELECTRIC_KNOBS, parse_instrument
from .operator_oscillators import parse_operator_fm
from .midi_devices import CLIP_SCALES, is_stock_note_echo, parse_midi
from .sample_assets import SAMPLE_EXTENSIONS, sample_info


DEVICES = "DeviceChain/DeviceChain/Devices/"
MIXER = "DeviceChain/Mixer"
SEND_HOLDERS = MIXER + "/Sends/TrackSendHolder"
SAMPLE_CONTROLLERS = {PITCH_BEND: "pitch_bend", "opHostChannelPressure": "channel_pressure",
                      "opHostModWheel": "cc1"}


def clip_scale(clip, *, field="IsInKey"):
    enabled = value(clip, field, "false")
    if enabled == "false":
        return None
    if enabled != "true":
        raise ValueError(f"invalid clip scale state {enabled!r}")
    try:
        root = int(value(clip, "ScaleInformation/Root"))
        scale_id = value(clip, "ScaleInformation/Name")
    except (KeyError, ValueError) as error:
        raise ValueError("invalid clip scale metadata") from error
    if not 0 <= root <= 11:
        raise ValueError(f"invalid clip scale root {root}")
    if scale_id not in CLIP_SCALES:
        raise ValueError(f"unsupported clip scale ID {scale_id!r}")
    return root, CLIP_SCALES[scale_id]


def bind_resonator_scales(effects, live, clips):
    scaled = [fx for fx in effects if fx["controls"].get("use_scale")
              or any(point[1] for point in fx.get("automation", {}).get("use_scale", ()))]
    if not scaled:
        return
    contexts = [(start, end, clip_scale(clip)) for clip, (start, end) in clips.items()]
    fallback = clip_scale(live, field="InKey")
    lanes = resonators.resonator_scale_lanes(fallback, sorted(contexts, key=lambda c: c[:2]))
    for effect in scaled:
        for control, points in lanes.items():
            effect["controls"][control] = points[0][1]
            if len(points) > 1:
                effect.setdefault("automation", {})[control] = points


def clip_segments(bounds, loop):
    cursor, end = bounds
    position = loop["offset"]
    while cursor < end:
        length = end - cursor
        if loop["loop"]:
            length = min(length, loop["loop_end"] - position)
        if cursor + length <= cursor:
            raise ValueError("clip loop cannot advance at this beat position")
        yield cursor, position, length
        cursor += length
        position = loop["loop_start"]


def clip_controller_lanes(track, clip, *, sfizz=False, sampler=False, expression=False):
    indexes = {index: label for label, (index, *_) in CLIP_CONTROLLERS.items()}
    if expression:
        indexes.update({13: "cc11", 66: "cc64", 76: "cc74"})
    if sampler:
        indexes[6] = "cc4"
    if sfizz:
        # Live reserves slots 0 and 1 for bend and pressure; CCn is slot n + 2.
        indexes.update((cc + 2, f"cc{cc}") for cc in range(120))
    fields = {f"MidiControllers/ControllerTargets.{i}": label for i, label in indexes.items()}
    result = {}
    lanes = clip_envelopes(track, clip, fields)
    if not lanes:
        return result
    bounds = clip_bounds(clip)
    loop = loop_settings(clip)
    for label, lane in lanes.items():
        low, high, scale = (-8192, 8191, 8192) if label == PITCH_BEND else (0, 127, 127)
        events = lane["points"]
        for event in events:
            if not low <= event[1] <= high:
                raise ValueError(f"invalid clip envelope point for {label}")
            event[1] /= scale
        points = []
        for cursor, position, length in clip_segments(bounds, loop):
            end = position + length
            points.append([cursor, envelope_value(events, position)])
            points.extend([cursor + beat - position, v] for beat, v in events if position < beat < end)
            points.append([cursor + length, envelope_value(events, end, left_limit=True)])
        if points:
            result[label] = points
    return result


def _append_controller_lane(lanes, key, points, *, zero_at_start=True):
    lane = lanes.setdefault(key, [])
    start = points[0][0]
    if lane and start < lane[-1][0]:
        raise ValueError("overlapping controller clips")
    if zero_at_start and not lane and start > 0:
        lane.append([0, 0])
    if lane and start > lane[-1][0]:
        lane.append([start, lane[-1][1]])
    lane.extend(points)


def add_controller_lanes(item, track, clip, *, midi_key_source=False):
    # Controller messages reach each instrument, independently of note zones.
    patches = list(rack_instruments(rack_strips(item)))
    kinds = {patch["kind"] for patch in patches}
    if "sfizz" in kinds and any(value(clip, field, "-1") != "-1"
                                for field in ("BankSelectCoarse", "BankSelectFine", "ProgramChange")):
        raise ValueError("sfizz clip MIDI bank and program changes are unsupported")
    expression = any(mod["name"] == "Expression Control" for strip in rack_strips(item)
                     for mod in strip.get("modulators", ()))
    lanes = clip_controller_lanes(track, clip, sfizz=kinds == {"sfizz"}, sampler="sampler" in kinds,
                                  expression=expression)
    if expression:
        for key, points in lanes.items():
            controller = "cc1" if key == "opHostModWheel" else key
            _append_controller_lane(item.setdefault("expression_controls", {}), controller, points)
        if kinds != {"sfizz"}:
            lanes = {k: lane for k, lane in lanes.items() if k in CLIP_CONTROLLERS or k == "cc4"}
    if midi_key_source and PITCH_BEND in lanes:
        _append_controller_lane(item.setdefault("midi_controllers", {}), "bend", lanes[PITCH_BEND])
    if not lanes:
        return
    if not patches and not (midi_key_source and lanes.keys() <= {PITCH_BEND}):
        raise ValueError("clip MIDI controllers require a supported instrument")
    for patch in patches:
        if expression and patch["kind"] not in ("sampler", "sfizz", "operator_fm", "drift", *STRIKE_CONTROLLERS):
            continue
        bind_controller_lanes(patch, lanes)


def bind_controller_lanes(instrument, lanes):
    kind = instrument["kind"]
    if kind in ("sampler", "sfizz"):
        controllers = instrument.setdefault("midi_controllers", {})
        for key, points in lanes.items():
            _append_controller_lane(controllers, SAMPLE_CONTROLLERS.get(key, key), points,
                                    zero_at_start=kind == "sampler")
        return
    if "cc4" in lanes:
        raise ValueError(f"unsupported clip MIDI CC4 for {kind}")
    if kind not in ("operator_fm", "drift") and kind not in STRIKE_CONTROLLERS:
        raise ValueError(f"unsupported clip MIDI controllers for {kind}")
    controls = instrument["controls"]
    for key, points in lanes.items():
        _, source, drift_source = CLIP_CONTROLLERS[key]
        if kind == "drift":
            if drift_source is None:
                raise ValueError("Drift clip pitch bend")
            if drift_source not in instrument.get("controller_sources", ()):
                continue
            key = "driftHost" + source
        else:
            if kind in STRIKE_CONTROLLERS:
                prefix, bend = key.removeprefix("opHost") + "Target", "bendRange"
            else:
                prefix, bend = "opMatrix" + source, "opBendRange"
            routed = any(v for k, v in controls.items() if k.startswith(prefix))
            if not routed and not (key == PITCH_BEND and controls.get(bend)):
                continue
        _append_controller_lane(instrument.setdefault("automation", {}), key, points)


def note_expression(clip):
    """Live stores note-relative times in beats and values in MIDI units."""
    controllers = {"-2": "note_bend", "-1": "channel_pressure", "74": "slide"}
    lanes = defaultdict(dict)
    for lane in clip.findall("Notes/PerNoteEventStore/EventLists/*"):
        key = controllers.get(lane.get("CC"))
        note = lanes[lane.get("NoteId")]
        if not key or key in note or lane.tag != "PerNoteEventList":
            raise ValueError("unknown or duplicate per-note expression lane")
        low, high, divisor = (-8192, 8192, 8192) if key == "note_bend" else (0, 127, 127)
        points = []
        for point in lane.findall("Events/*"):
            time = float(point.get("TimeOffset", "nan"))
            level = float(point.get("Value", "nan"))
            if (point.tag != "PerNoteEvent" or not low <= level <= high or not math.isfinite(time)
                    or time < (points[-1][0] if points else 0)):
                raise ValueError(f"invalid per-note {key} event")
            points.append([time, level/divisor])
        if points:
            note[key] = points
    return lanes


def clip_events(clip, groove, loop_start, scale, seed):
    """Apply the groove once, before drawing probability and velocity on each pass."""
    lanes = defaultdict(list)
    expression = note_expression(clip)
    for pitch, note in enabled_notes(clip):
        probability = float(note.get("Probability", 1))
        deviation = float(note.get("VelocityDeviation", 0))
        velocity = float(note.attrib["Velocity"])
        release_velocity = float(note.get("OffVelocity", 64))
        beat = float(note.attrib["Time"])
        duration = float(note.attrib["Duration"])
        if not (0 <= pitch <= 127 and 1 <= velocity <= 127 and 0 <= release_velocity <= 127
                and 0 <= probability <= 1 and -127 <= deviation <= 127
                and math.isfinite(beat) and 0 < duration < math.inf):
            raise ValueError(f"invalid MIDI event on pitch {pitch}")
        if groove:
            beat, duration, velocity = groove.apply(pitch, beat, duration, velocity, seed, loop_start)
        extra = (release_velocity,) if release_velocity != 64 or scale is not None else ()
        if scale is not None:
            extra += (scale,)
        if curves := expression.get(note.get("NoteId")):
            extra = (release_velocity, scale, curves)
        lanes[pitch].append((pitch, velocity, beat, duration, probability, deviation, *extra))
    for lane in lanes.values():
        if groove:
            # Quantized ties favor longer gates, then the later source hit.
            lane.reverse()
            lane.sort(key=lambda n: (n[2], -n[3]))
        else:
            lane.sort(key=lambda n: n[2])

    # Initially tied pitches ascend. Each new hit queues behind those already waiting.
    sequence = count()
    return list(heapq.merge(*(lanes[p] for p in sorted(lanes)), key=lambda n: (n[2], next(sequence))))


def clip_notes(clip, *, include_scale=False, allow_expression=False, grooves=None, seed=0):
    if value(clip, "Disabled", "false") == "true":
        return []
    groove_id = value(clip, "GrooveSettings/GrooveId", "-1")
    groove = None
    if groove_id != "-1":
        if grooves is None:
            raise ValueError(f"missing Groove Pool entry {groove_id}")
        groove = grooves(groove_id)
    if clip.find("Notes/NoteProbabilityGroups/*") is not None:
        raise ValueError("grouped note probability")
    if not allow_expression and clip.find("Notes/PerNoteEventStore/EventLists/*") is not None:
        raise ValueError("per-note expression")
    scale = clip_scale(clip) if include_scale else None
    bounds = clip_bounds(clip)
    loop = loop_settings(clip)
    events = clip_events(clip, groove, loop["loop_start"], scale, seed)
    rng = Random(seed)
    notes = []
    # Pickups whose releases lie beyond the loop are never revisited.
    loop_end = loop["loop_end"] if loop["loop"] else math.inf
    for cursor, position, length in clip_segments(bounds, loop):
        for pitch, vel, beat, duration, probability, deviation, *extra in events:
            offset = beat - position
            # Ignore rounding dust at the exclusive end of a partial loop.
            if offset < -1e-10 or offset >= length - 1e-10:
                continue
            offset = max(0, offset)
            if probability < 1 and rng.random() >= probability:
                continue
            if deviation:
                vel = rng.uniform(vel, min(127, max(1, vel + deviation)))
            if beat < loop["loop_start"] and beat + duration > loop_end + 1e-10:
                duration = bounds[1] - (cursor + offset)
            else:
                duration = min(duration, length - offset)
            notes.append((pitch, vel, cursor + offset, duration, *extra))
    return retrigger(notes) if groove else notes


class ConversionError(ValueError):
    """One or more unsupported settings in the saved Arrangement."""


# Static mappings from saved device parameters to editable renderer controls.
AUTOMATION_FIELDS = {
    **DEVICE_AUTOMATION,
    **{tag: macros.fields(tag) for tag in racks.RACKS},
    "LoungeLizard": ELECTRIC_KNOBS,
    "StringStudio": TENSION_KNOBS,
    "MultiSampler": {"Player/SampleSelector": "selector", "VolumeAndPan/Volume": "volume",
                     "VolumeAndPan/Panorama": "pan", "Filter/Slot/Value/SimplerFilter/Freq": "cutoff",
                     "Filter/Slot/Value/SimplerFilter/Res": "resonance"},
    "InstrumentImpulse": {f"{name}.{i}": f"{control}.{i}" for i in range(len(racks.PAD_KEYS))
                          for name, control in racks.PAD_LANES.items()},
    "Corpus": {"Frequency": "frequency", "DryWet": "wet", "Drive": "drive",
               "StereoWidth": "width", "Decay": "decay", "Detune": "detune"},
    "Collision": {"Volume": "level", "Mallet/Volume": "malletVolume",
                  "Mallet/Stiffness": "malletStiffness", "Noise/Volume": "noiseVolume",
                  "Resonator1/Volume": "volume1", "Resonator2/Volume": "volume2"},
    "TrackSendHolder": {"Send": "level"},
    "MixerDevice": {"Volume": "level", "Panorama": "pan", "Speaker": ("activator", "BoolEvent")},
    "Mixer": {"Volume": "level", "Pan": "pan", "Speaker": ("speaker", "BoolEvent"),
              "SplitStereoPanL": "left", "SplitStereoPanR": "right"},
    "StereoGain": {"Gain": "level", "Balance": "balance", "StereoWidth": "width",
                   "ChannelMode": ("input_mode", "EnumEvent"), "Mono": ("mono", "BoolEvent"),
                   "PhaseInvertL": ("invert_l", "BoolEvent"), "PhaseInvertR": ("invert_r", "BoolEvent"),
                   "Mute": ("mute", "BoolEvent"), "BassMono": ("bass_mono", "BoolEvent"),
                   "BassMonoFrequency": "bass_hz", "DcFilter": ("dc_filter", "BoolEvent")},
    "Reverb": {"FreezeOn": ("freeze", "BoolEvent"), "MixDirect": "wet"},
    "Chorus2": {"Mode": ("mode", "EnumEvent"), "Amount": "amount", "Width": "width", "Rate": "rate",
                "Warmth": "warmth", "DryWet": "wet", "OutputGain": "output"},
    "Saturator": {"PreDrive": "drive_db", "PostDrive": "output_db", "DryWet": "mix"},
    "Overdrive": {"Drive": "drive", "Tone": "tone", "DryWet": "mix", "PreserveDynamics": "dynamics"},
    "Limiter": {"Gain": "gain_db", "Ceiling": "ceiling_db", "LinkAmount": "link"},
    "AutoFilter2": {"Filter_Frequency": "hz", "Filter_Resonance": "resonance", "Filter_Drive": "drive",
                    "Filter_Morph": "morph", "Output": "output", "DryWet": "mix", "SoftClipOn": ("clip", "BoolEvent")},
    "ChannelEq": {"MidFrequency": "hz", "LowShelfGain": "low", "MidGain": "mid",
                  "HighShelfGain": "high", "Gain": "level", "HighpassOn": ("highpass", "BoolEvent")},
    "Operator": {"Globals/Volume": "opVolume", "Globals/Panorama": "opPan",
                 "Filter/Frequency": "opCutoff", "Filter/Resonance": "opResonance",
                 **{f"Operator.{i}/{field}": f"{control}{i}" for i in range(4)
                    for field, control in (("Volume", "opLevel"), ("Feedback", "opFeedback"),
                                           ("Tune/Coarse", "opCoarse"), ("Tune/Fine", "opFine"))}},
}


def automation_fields(device):
    if device.tag == "Delay":
        fields = {"Feedback": "feedback", "DryWet": "wet", "Freeze": ("freeze", "BoolEvent"),
                  "Modulation_AmountTime": "time_amount", "Modulation_AmountFilter": "filter_amount"}
        if value(device, "DelayLine_SyncL") == "false":
            fields["DelayLine_TimeL"] = "seconds"
        if value(device, "DelayLine_Link") == "false" and value(device, "DelayLine_SyncR") == "false":
            fields["DelayLine_TimeR"] = "seconds_right"
        return fields
    if device.tag == "FilterDelay":
        taps = [i for i in range(1, 4) if value(device, f"On{i}") == "true"]
        fields = {"DryVolume": "dry"}
        for i in taps:
            suffix = "" if len(taps) == 1 else f"_{i}"
            tap_fields = {"Pan": "pan", "Volume": "level", "Feedback": "feedback"}
            if value(device, f"FilterOn{i}") == "true":
                tap_fields.update(MidFreq="hz", BandWidth="octaves")
            if value(device, f"DelayTimeSwitch{i}") == "false":
                tap_fields["DelayTime"] = "milliseconds"
            else:
                fields[f"BeatDelayEnum{i}"] = ("sync_division" + suffix, "EnumEvent")
                tap_fields["BeatDelayOffset"] = "sync_offset"
            fields.update({f"{field}{i}": control + suffix for field, control in tap_fields.items()})
        return fields
    return AUTOMATION_FIELDS.get(device.tag, {})


def device_owners(track):
    for device in track.findall(DEVICES + "*"):
        yield device
        if device.tag in racks.RACKS:
            yield from device.iterfind(".//Devices/*")
            yield from device.iterfind(".//MixerDevice")


def automation(track, mappings=None):
    """Bind arrangement envelopes by their saved automation target IDs."""
    targets = {}
    fields = {}
    note_echo_targets = set()
    lanes = macros.Automation()
    mappings = mappings or modulators.Mappings(())
    for owner in [*track.findall(MIXER), *track.findall(SEND_HOLDERS), *device_owners(track)]:
        if owner in mappings.sources:
            name = mappings.sources[owner]["name"]
            for param in owner.findall("ParameterList/ParameterList/*"):
                target = param.find("Timeable/AutomationTarget")
                key = value(param, "Name")
                if target is not None and key in modulators.AUTOMATABLE.get(name, ()):
                    targets[target.get("Id")] = owner, key, "FloatEvent"
        if is_stock_note_echo(owner):
            device_targets = owner.findall("On/AutomationTarget")
            if value(owner, "On", "true") == "true":
                device_targets.extend(owner.findall("ParameterList/ParameterList/*/Timeable/AutomationTarget"))
            note_echo_targets.update(target.get("Id") for target in device_targets)
        for field, binding in automation_fields(owner).items():
            parameter = owner.find(field)
            if parameter is None:
                continue
            key, event = binding if isinstance(binding, tuple) else (binding, "FloatEvent")
            fields[parameter] = owner, key, event
            target = parameter.find("AutomationTarget")
            if target is not None:
                targets[target.get("Id")] = fields[parameter]
    for envelope in track.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope"):
        events = envelope.findall("Automation/Events/*")
        if events and note_echo_targets:
            target = value(envelope, "EnvelopeTarget/PointeeId", "")
            if target in note_echo_targets:
                raise ValueError(f"unsupported Note Echo automation target {target}")
        if not any(float(event.attrib["Time"]) >= 0 for event in events):
            continue
        target = value(envelope, "EnvelopeTarget/PointeeId")
        if target not in targets:
            raise ValueError(f"unsupported track automation target {target}")
        owner, control, expected = targets[target]
        label = f"{owner.tag}/{control}"
        points = [automation_point(event, label, expected) for event in events]
        if owner.tag == "FilterDelay" and control.partition("_")[0] == "milliseconds":
            for _, setting, *_ in points:
                if not 1 <= setting <= 999:
                    raise ValueError(f"invalid free time {setting:g} ms for {label}")
        if len(points) > 1 and points[0][0] >= 0:
            # Live reserves the first event for the initial envelope value.
            points = points[1:]
        for point in points:
            point[0] = max(0, point[0])
        owner_lanes = lanes.setdefault(owner, {})
        if control in owner_lanes:
            raise ValueError(f"duplicate automation for {label}")
        owner_lanes[control] = points
    mappings.bind(fields, lanes)
    for device in track.findall(DEVICES + "*"):
        if device.tag in racks.RACKS:
            macros.resolve(device, fields, lanes)
    for device, controls in lanes.items():
        for key, points in controls.items():
            macros.normalize(device.tag, key, points)
    return lanes


def read_sends(track, returns, lanes, pre, item, errors):
    """Read each return slot once, including its optional gain envelope."""
    active = set()
    seen = set()
    for holder in track.findall(SEND_HOLDERS):
        slot = int(holder.attrib["Id"])
        if not 0 <= slot < len(returns):
            raise ValueError(f"unknown return slot {slot}")
        ret = returns[slot]
        return_id = ret.attrib["Id"]
        key = "ReturnTrack" + return_id
        if key in seen:
            raise ValueError(f"duplicate send slot {slot}")
        seen.add(key)
        gain = float(value(holder, "Send"))
        if not 0 <= gain <= 1:
            raise ValueError(f"invalid send gain {gain} for slot {slot}")
        if value(holder, "EnabledByUser", "true") != "true":
            continue
        points = lanes.get(holder, {}).get("level")
        if points is not None and any(not 0 <= point[1] <= 1 for point in points):
            raise ValueError("invalid automated send level")
        if modulation := lanes.modulation.get(holder):
            item.setdefault("send_modulation", {})[key] = modulation["level"]
        elif (max(point[1] for point in points) if points is not None else gain) <= .000316228:
            continue
        if points is not None:
            item.setdefault("send_automation", {})[key] = points
        if gain > .000316228:
            item["sends"][key] = gain
        if str(slot) in pre:
            item.setdefault("pre_sends", []).append(key)
        if track.tag == "ReturnTrack":
            errors.append(f"{item['name']}: unsupported send to {value(ret, 'Name/EffectiveName')}")
        active.add(return_id)
    return active


def read_mixer(track, name, lanes):
    mixer = track.find(MIXER)
    if mixer is None:
        raise ValueError("missing mixer")
    split = integer(mixer, "PanMode", 1)
    if value(track, "Freeze", "false") == "true":
        raise ValueError("frozen track")
    if value(mixer, "CrossFadeState", "1") != "1":
        raise ValueError("crossfader assignment")
    level = number(mixer, "Volume", 0, 64)
    item = dict(name=name, id=track.tag + track.get("Id", ""), effects=[], level=level,
                pan=number(mixer, "Pan", -1, 1))
    if split:
        item["split_pan"] = [number(mixer, "SplitStereoPan"+side, -1, 1) for side in "LR"]
    controls = lanes.get(mixer, {}).copy()
    if "speaker" in controls:
        item["speaker"] = controls.pop("speaker")
    elif value(mixer, "Speaker") == "false":
        item["level"] = 0
        controls.pop("level", None)
    for key in (("pan",) if split else ("left", "right")):
        controls.pop(key, None)
    if modulation := lanes.modulation.get(mixer):
        if not modulation.keys() <= controls.keys():
            raise ValueError("modulation of an inactive mixer control")
        item["modulation"] = modulation
    if controls:
        item["automation"] = controls
    if track.find("TrackDelay/Value") is not None and (delay := number(track, "TrackDelay/Value")):
        samples = value(track, "TrackDelay/IsValueSampleBased", "false") == "true"
        if samples and not delay.is_integer():
            raise ValueError("fractional track delay in samples")
        item["delay_samples" if samples else "delay_ms"] = delay
    return item


def read_devices(track, item, path, tempo, errors, lanes, *, devices=DEVICES, global_groove=0,
                 midi_key_source=False, asset_root=None, clip_envelopes=False):
    name = item["name"]
    is_midi = "midi" in item

    def read_chain(branch, chain):
        devices = racks.BRANCH_DEVICES if "midi" in chain else racks.AUDIO_DEVICES
        read_devices(branch, chain, path, tempo, errors, lanes, devices=devices, global_groove=global_groove,
                     asset_root=asset_root, clip_envelopes=clip_envelopes)

    for device in track.findall(devices + "*"):
        device_lanes = lanes.get(device)
        enabled = value(device, "On", "true") != "false" or bool(device_lanes and "active" in device_lanes)
        label = value(device, "UserName", "") or ("Note Echo" if is_stock_note_echo(device) else device.tag)
        before_instrument = is_midi and "instrument" not in item
        destination = "instrument" if before_instrument else "effects"
        try:
            if modulator := modulators.stock_name(device):
                if (modulator in modulators.MIDI) != before_instrument:
                    raise ValueError(f"unsupported {modulator} device order")
                if source := lanes.sources.get(device):
                    source["index"] = len(item["midi" if before_instrument else "effects"])
                    if device_lanes:
                        source["automation"] = device_lanes
                    item.setdefault("modulators", []).append(source)
                continue
            if device.tag in racks.RACKS:
                audio = device.tag == "AudioEffectGroupDevice"
                if audio == before_instrument:
                    raise ValueError(f"unsupported {device.tag} device order")
                parsed = racks.read_rack(device, item, lanes, read_chain, enabled)
                device_lanes = None  # The selector controls the rack's branches.
            elif (parsed := parse_effect(device, tempo, automation=device_lanes)) is not None:
                if before_instrument:
                    raise ValueError("audio effect before instrument")
                if device.tag in DEVICE_AUTOMATION and not (device_lanes and "active" in device_lanes):
                    parsed["controls"].pop("active", None)
            elif not before_instrument:
                raise ValueError(f"unsupported {device.tag} or device order")
            elif device.tag == "InstrumentImpulse":
                parsed = racks.impulse(device, item, path, device_lanes or {}, lanes.links.get(device, {}))
                device_lanes = None  # Each pad owns its strike automation.
            elif (parsed := parse_midi(device, tempo, global_groove=global_groove)) is not None:
                destination = "midi"
            else:
                parsed = (parse_operator_fm(device, tempo, device_lanes or {}, links=lanes.links.get(device))
                          if device.tag == "Operator" and (clip_envelopes or device in lanes)
                          else parse_instrument(device, path, tempo, asset_root=asset_root))
                if parsed is None:
                    raise ValueError(f"unsupported {device.tag} or device order")
            if device.tag == "StereoGain" and device_lanes and "bass_mono" in device_lanes:
                parsed["controls"]["bass_hz"] = number(device, "BassMonoFrequency", 50, 500)
            if destination == "instrument":
                item["instrument"] = parsed
            else:
                item[destination].append(parsed)
            if device.tag != "InstrumentImpulse" and lanes.links.get(device):
                parsed["macro_links"] = lanes.links[device]
            if modulation := lanes.modulation.get(device):
                parsed["modulation"] = modulation
            parsed.update(name=label, enabled=enabled)
            if device_lanes:
                parsed["automation"] = device_lanes
                if device.tag == "FilterDelay":
                    filter_delay_automation(device, parsed, tempo)
        except (KeyError, ValueError, OSError) as error:
            if enabled:
                errors.append(f"{name}, {device.tag} [{device.get('Id')}] ({label}): {error}")
    if is_midi and "instrument" not in item and not midi_key_source:
        errors.append(f"{name}: missing supported instrument")


def collect_sidechains(strip, detector_ids, midi_key_sources):
    # Keep muted or unrouted source tracks available for pre-fader detection.
    switched = {value(envelope, "EnvelopeTarget/PointeeId", "") for envelope in
                strip.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope")
                if envelope.find('Automation/Events/BoolEvent[@Value="true"]') is not None}
    for device in device_owners(strip):
        try:
            if value(device, "On", "true") != "false" and (source := midi_sidechain(device)):
                midi_key_sources.add(source["track"])
        except ValueError:
            # read_devices reports invalid settings with their track and device names.
            pass
        sc = device.find("SideChain")
        if sc is None:
            continue
        target = sc.find("OnOff/AutomationTarget") if device.tag in ("GlueCompressor", "MultibandDynamics") else None
        if value(sc, "OnOff", "false") == "true" or (target is not None and target.get("Id") in switched):
            route = value(sc, "RoutedInput/Routable/Target", "").split("/")
            if len(route) == 3 and route[1].startswith("Track."):
                detector_ids.add(route[1][6:])


def _clip_error(track_name, clip, error):
    return f"{track_name}, clip {value(clip, 'Name', '(unnamed)')}: {error}"


def output_target(track):
    route = value(track, "DeviceChain/AudioOutputRouting/Target")
    if route == "AudioOut/GroupTrack":
        return "GroupTrack" + value(track, "TrackGroupId")
    match = re.fullmatch(r"AudioOut/Track\.(\d+)/TrackIn", route)
    if match:
        return "AudioTrack" + match[1]
    if route in ("AudioOut/Main", "AudioOut/Master"):
        return "Main"
    if route == "AudioOut/None":
        return None
    raise ValueError(f"output routing {route}")


def monitoring(track):
    mode = value(track, "DeviceChain/MainSequencer/MonitoringEnum", "1")
    armed = value(track, "DeviceChain/MainSequencer/Recorder/IsArmed", "false") == "true"
    return mode == "0" or (mode == "1" and armed)


def parse(path, *, asset_root=None, seed=0):
    path = Path(path).resolve()
    with gzip.open(path) as stream:
        root = ET.parse(stream).getroot()
    if not root.get("MinorVersion", "").startswith("12."):
        raise ValueError("expected a Live 12 Set")
    live = root.find("LiveSet")
    if live is None or (saved_tracks := live.find("Tracks")) is None:
        raise ValueError("missing LiveSet or Tracks")
    main = live.find("MainTrack")
    if main is None:
        main = live.find("MasterTrack")
    if main is None:
        raise ValueError("missing main track")
    try:
        tempo = fixed_tempo(main, reject_changes=True)
    except (KeyError, ValueError) as error:
        raise ConversionError(f"{value(main, 'Name/EffectiveName', main.tag)}: {error}") from error
    global_groove = float(value(main, MIXER + "/GlobalGrooveAmount", "0"))
    grooves = groove_pool(live, global_groove)
    tracks = list(saved_tracks)
    try:
        mappings = modulators.Mappings((dev for track in [*tracks, main] for dev in device_owners(track)), seed)
    except ValueError as error:
        raise ConversionError(str(error)) from error
    detector_ids, midi_key_sources = set(), set()
    track_names = {t.get("Id"): value(t, "Name/EffectiveName", t.tag) for t in tracks}
    audio_track_ids = {"MidiTrack" + t.get("Id", ""): t.tag + t.get("Id", "")
                       for t in tracks if t.tag in ("AudioTrack", "GroupTrack")}
    for modulator in mappings.sources.values():
        if tap := modulator.get("sidechain"):
            detector_ids.add(tap["track"].removeprefix("MidiTrack"))
            tap["track"] = audio_track_ids.get(tap["track"], tap["track"])
    destinations = set()
    collect_sidechains(main, detector_ids, midi_key_sources)
    for track in tracks:
        collect_sidechains(track, detector_ids, midi_key_sources)
        target = value(track, "DeviceChain/AudioOutputRouting/Target", "")
        if target.startswith("AudioOut/Track."):
            destinations.add(target.split("/")[1].partition(".")[2])
        if track.tag == "AudioTrack" and monitoring(track):
            source = value(track, "DeviceChain/AudioInputRouting/Target", "")
            if source.startswith("AudioIn/Track."):
                detector_ids.add(source.split("/")[1].partition(".")[2])
    returns = [t for t in tracks if t.tag == "ReturnTrack"]
    song = {"tempo": tempo, "end": 0, "tracks": [], "returns": []}
    tuning_system = live.find("TuningSystems/TuningSystem")
    tuning = None
    errors = []
    active_returns = set()
    if len(track_names) != len(tracks):
        errors.append("duplicate track ID")
    has_arrangement_clip = False
    pre = {elem.get("Id") for elem in live.findall("SendsPre/*") if elem.get("Value") == "true"}
    for track in [*(t for t in tracks if t.tag != "ReturnTrack"), *returns, main]:
        name = value(track, "Name/EffectiveName", track.tag)
        kind = {"MidiTrack": "Midi", "AudioTrack": "Audio"}.get(track.tag)
        is_midi = kind == "Midi"
        try:
            events = track.findall("DeviceChain/MainSequencer/*/ArrangerAutomation/Events/*") if kind else ()
            has_arrangement_clip |= bool(events)
            clips = {}
            for clip in events:
                try:
                    if clip.tag != kind + "Clip":
                        raise ValueError(f"unsupported {track.tag} event {clip.tag}")
                    start, end = clip_bounds(clip)
                except ValueError as error:
                    errors.append(_clip_error(name, clip, error))
                    continue
                song["end"] = max(song["end"], end)  # Disabled clips also set the render length.
                if value(clip, "Disabled", "false") != "true":
                    clips[clip] = (start, end)
            # Only a saved mute requires reading activator automation before pruning empty tracks.
            muted = value(track, MIXER + "/Speaker", "true") == "false"
            lanes = automation(track, mappings) if muted else None
            if muted and "speaker" in lanes.get(track.find(MIXER), {}):
                muted = False
            detector_source = track.get("Id") in detector_ids
            midi_key_source = track.tag + track.get("Id", "") in midi_key_sources
            audible = not muted or detector_source
            bus = track.tag == "GroupTrack"
            incoming = None
            receiving = track.get("Id") in destinations
            if kind and (audible or receiving):
                no_input = kind + "In/None"
                route = value(track, f"DeviceChain/{kind}InputRouting/Target", no_input)
                listening = monitoring(track)
                if listening and route != no_input:
                    incoming = sidechain_track(route, "AudioIn", "PreFxOut", "PostFxOut", "TrackOut", "PostMixerOut")
                    if is_midi or incoming is None:
                        source = route.removeprefix(kind + "In/Track.").split("/")[0]
                        origin = f" from {track_names[source]}" if source in track_names else ""
                        label = "MIDI" if is_midi else "audio"
                        raise ValueError(f"active monitored {label} input {route}{origin}")
                if not is_midi and (incoming or receiving):
                    if not listening:
                        raise ValueError("routed audio destination requires input monitoring")
                    bus = True
                    clips.clear()  # Live plays the monitored input instead of the Arrangement.
            if kind and not (bus or clips or detector_source or midi_key_source
                             or any(device in mappings.sources for device in device_owners(track))):
                continue
            if track.tag == "ReturnTrack" and track.get("Id") not in active_returns:
                continue
            if lanes is None:
                lanes = automation(track, mappings)
            if track is not main and not (audible or midi_key_source or bus):
                continue
            if not kind and not bus and track.tag not in ("MainTrack", "MasterTrack", "ReturnTrack"):
                raise ValueError(f"unsupported {track.tag}")
            item = read_mixer(track, name, lanes)
            if track is not main:
                destination = output_target(track)
                if destination and destination != "Main":
                    if track.tag == "ReturnTrack":
                        raise ValueError("return routing to another track")
                    item["output"] = destination
                item["direct"] = audible and destination == "Main"
                item["sends"] = {}
                active_sends = read_sends(track, returns, lanes, pre, item, errors) if not muted else set()
                if not (destination or bus or active_sends or detector_source or midi_key_source):
                    continue
                active_returns.update(active_sends)
            if kind or bus:
                song["tracks"].append(item)
                if bus:
                    item["bus"] = True
                    if incoming:
                        item["audio_input"] = incoming
                elif is_midi:
                    item.update(midi=[], notes=[])
                else:
                    item["audio_clips"] = []
            elif track is main:
                song["main"] = item
            else:
                song["returns"].append(item)
            read_devices(track, item, path, tempo, errors, lanes, global_groove=global_groove,
                         midi_key_source=midi_key_source, asset_root=asset_root,
                         clip_envelopes=is_midi and any(c.find("Envelopes/Envelopes/*") is not None for c in clips))
            # Saved sidechain routes identify a track number without its type.
            effects = [fx for strip in rack_strips(item) for fx in strip["effects"]]
            for source in [incoming, *(fx["sidechain"] for fx in effects if "sidechain" in fx)]:
                if source:
                    source["track"] = audio_track_ids.get(source["track"], source["track"])
            resonant_effects = [fx for fx in effects if fx["kind"] == "resonators"]
            if resonant_effects and tuning_system is not None:
                if tuning is None:
                    tuning = resonators.resonator_tuning(tuning_system)
                for effect in resonant_effects:
                    effect["tuning"] = tuning
            elif resonant_effects:
                bind_resonator_scales(resonant_effects, live, clips)
            if not clips:
                continue
            include_scale = is_midi and any(device["enabled"] and device.get("use_current_scale")
                                            for strip in rack_strips(item) for device in strip.get("midi", ()))
            expression = is_midi and {p["kind"] for p in rack_instruments(rack_strips(item))} == {"sampler"}
            # Keep equal-start MIDI clips in Arrangement order.
            order = (lambda c: clips[c][0]) if is_midi else clips.__getitem__
            for clip in sorted(clips, key=order):
                try:
                    if is_midi:
                        add_controller_lanes(item, track, clip, midi_key_source=midi_key_source)
                        clip_seed = f"{seed}:{item['id']}:{clip.get('Id')}:{clips[clip][0]}"
                        item["notes"].extend(clip_notes(clip, include_scale=include_scale, allow_expression=expression,
                                                       grooves=grooves, seed=clip_seed))
                    else:
                        append_audio_clip(item["audio_clips"], track, clip, path, tempo, *clips[clip])
                except (ValueError, OSError) as error:
                    errors.append(_clip_error(name, clip, error))
            if is_midi:
                item["notes"].sort(key=lambda n: n[2])
        except (ValueError, KeyError) as error:
            errors.append(f"{name}: {error}")
    end = song["end"]
    for item in song["tracks"]:
        instrument = item.get("instrument")
        if instrument and instrument["enabled"]:
            try:
                try:
                    notes = post_fx(item, item["notes"], tempo, end)
                except UnboundedNoteEcho:
                    notes = post_fx(item, item["notes"], tempo, end, echo_end=end)
                validate_instrument_notes(instrument, notes, tempo, end_beat=end)
            except ValueError as error:
                errors.append(f"{item['name']}: {error}")
    if not has_arrangement_clip:
        errors.append("no Arrangement audio or MIDI clips")
    if errors:
        raise ConversionError("\n".join(errors))
    try:
        if mappings.sources:
            mappings.check(song)
        routing_plan(song)
    except ValueError as error:
        raise ConversionError(str(error)) from error
    return song


def copy_runtime(project, kinds):
    """Bundle the Faust programs used by this Set and their local libraries."""
    runtime = Path(__file__).with_name("runtime")
    available = {path.name for path in runtime.iterdir() if path.suffix in (".dsp", ".lib")}
    pending = {kind + ".dsp" for kind in kinds}
    missing = pending - available
    if missing:
        raise FileNotFoundError("missing project Faust source: " + ", ".join(sorted(missing)))
    include = re.compile(r'\b(?:import|library|component)\s*\(\s*"([^"]+)"')
    needed = set()
    while pending:
        name = pending.pop()
        needed.add(name)
        imports = include.findall((runtime / name).read_text())
        pending.update(available.intersection(imports) - needed)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "requirements.txt", *(available - needed))
    shutil.copytree(runtime, project / "runtime", ignore=ignore)
    shutil.copyfile(runtime / "requirements.txt", project / "requirements.txt")
    (project / "render.py").write_text("from runtime.render import main\n\nmain()\n")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def project_output(output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        project = Path(staging) / "project"
        project.mkdir()
        yield project
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"destination already exists: {output}")
        project.rename(output)


def _copy_asset(project, source, relative):
    destination = project / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return relative.as_posix()


def convert(source, output, *, asset_root=None, seed=0):
    song = parse(source, asset_root=asset_root, seed=seed)
    with project_output(output) as project:
        strips = list(rack_strips(*song["tracks"], *song["returns"], song["main"]))
        required = {"mixer", *(effect["kind"] for strip in strips for effect in strip["effects"]
                               if effect["kind"] != "audio_rack")}
        instruments = list(rack_instruments(strips))
        sources = [source for instrument in instruments for source in instrument.get("sample_layers", [instrument])]
        for device in sources:
            if device["kind"] not in ("sfizz", "impulse_slot", "sampler"):
                required.add(device.get("sample_dsp", "sample") if device.get("sample") else device["kind"])
        copy_runtime(project, required)
        for index, device in enumerate(instruments):
            if device["kind"] != "sfizz":
                continue
            sfz = Path(device["sfz"])
            dependencies = device.get("sfz_dependencies", {})
            library = Path(os.path.commonpath([sfz.parent, *(Path(p).parent for p in dependencies.values())]))
            bundle = Path("sfizz") / str(index)
            for container, field, source in [(device, "sfz", sfz),
                                              *((dependencies, key, Path(path)) for key, path in dependencies.items())]:
                relative = bundle / "assets" / source.relative_to(library)
                container[field] = _copy_asset(project, source, relative)
            if "tuning_file" in device:
                scala = Path(device["tuning_file"])
                device["tuning_file"] = _copy_asset(project, scala, bundle / "tuning" / scala.name)
        snapshot = project.parent / "sample"
        copied = {}
        clips = [clip for track in song["tracks"] for clip in track.get("audio_clips", ())]
        for reference in [*sources, *clips]:
            if not (source := reference.get("sample")):
                continue
            sample = Path(source)
            if sample not in copied:
                shutil.copyfile(sample, snapshot)
                with snapshot.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                extension = SAMPLE_EXTENSIONS[sample_info(snapshot, aiff=True).format]
                relative = Path("samples") / (digest + extension)
                dest = project / relative
                dest.parent.mkdir(exist_ok=True)
                snapshot.replace(dest)
                copied[sample] = relative.as_posix()
            reference["sample"] = copied[sample]
        write_json(project / "arrangement.json", song)


def add_source_options(parser):
    parser.add_argument("set", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0, help="seed for MIDI clip and Modulator randomness")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_options(parser)
    parser.add_argument("--asset-root", type=Path, help="root directory of an external SFZ library")
    args = parser.parse_args()
    try:
        convert(args.set, args.output, asset_root=args.asset_root, seed=args.seed)
    except (ValueError, OSError, ET.ParseError, EOFError, KeyError) as error:
        parser.exit(1, f"{error}\n")
