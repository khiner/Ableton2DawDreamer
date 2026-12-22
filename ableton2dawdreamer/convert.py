"""Convert a limited Ableton Live 12 Arrangement to a standalone DawDreamer project."""

import argparse
from contextlib import contextmanager
from collections import defaultdict, deque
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

from . import analog, instruments, macros, midi_devices, modulators, physical, racks, resonators, sampler, tension
from .runtime.racks import instruments as rack_instruments, strips as rack_strips
from .audio_clips import AUDIO_ENVELOPES, append_audio_clip, freeze_clips
from .audio_effects import AUTOMATION as DEVICE_AUTOMATION, automation_fields as effect_fields, parse_effect
from .fx_delaylimit import delay_automation
from .grooves import clip_groove, groove_pool
from .live_xml import (ArrangementClip, automation_point, clip_targets, enabled_notes, fixed_tempo, integer,
                       midi_sidechain, number, sidechain_track, value)
from .runtime.instruments import validate_instrument_notes
from .runtime.midi import retrigger
from .runtime.parameters import EXTERNAL_BYPASS, OPERATOR_KNOBS, TENSION_KNOBS, clip_points, clip_segments
from .runtime.routing import MidiRouting, routing_plan
from .instruments import ELECTRIC_KNOBS, parse_instrument
from .operator_oscillators import parse_operator_fm
from .midi_devices import CLIP_SCALES, is_stock_note_echo, parse_midi
from .sample_assets import SAMPLE_EXTENSIONS, sample_info


DEVICES = "DeviceChain/DeviceChain/Devices/"
MIXER = "DeviceChain/Mixer"
SEND_HOLDERS = MIXER + "/Sends/TrackSendHolder"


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
    contexts = [(*clip.bounds, clip_scale(clip.node)) for clip in clips]
    fallback = clip_scale(live, field="InKey")
    lanes = resonators.resonator_scale_lanes(fallback, sorted(contexts, key=lambda c: c[:2]))
    for effect in scaled:
        for control, points in lanes.items():
            effect["controls"][control] = points[0][1]
            if len(points) > 1:
                effect.setdefault("automation", {})[control] = points


def midi_targets(track, kinds, strips=(), *, routed=False):
    # Slots 0 and 1 are pitch bend and pressure. CCn is slot n + 2.
    ccs = {1, 64}
    if "sampler" in kinds:
        ccs.add(4)
    if any(mod["name"] == "Expression Control" for strip in strips for mod in strip.get("modulators", ())):
        ccs.update((11, 74))
    slots = {0: "pitch_bend", 1: "channel_pressure"}
    slots.update((cc + 2, f"cc{cc}") for cc in (range(120) if routed or "sfizz" in kinds else ccs))
    return clip_targets(track, {f"MidiControllers/ControllerTargets.{i}": key for i, key in slots.items()})


def add_controller_lanes(item, clip, lanes, kinds, *, midi_key_source=False):
    """Merge clip envelopes in Arrangement order, holding each value across gaps."""
    start = clip.bounds[0]
    sfizz = "sfizz" in kinds
    if sfizz and any(value(clip.node, field, "-1") != "-1"
                     for field in ("BankSelectCoarse", "BankSelectFine", "ProgramChange")):
        raise ValueError("sfizz clip MIDI bank and program changes are unsupported")
    # A new clip without a pitch envelope centers a previous bend. Other
    # controllers (notably sustain and modulation) retain their last value.
    bend = item.get("midi_controllers", {}).get("pitch_bend")
    if bend and "pitch_bend" not in lanes and bend[-1][1] and start >= bend[-1][0]:
        if start > bend[-1][0]:
            bend.append([start, bend[-1][1]])
        bend.append([start, 0])
    if not lanes:
        return
    if not kinds and not midi_key_source:
        raise ValueError("clip MIDI controllers require a supported instrument")
    controllers = item.setdefault("midi_controllers", {})
    # A fabricated zero can overwrite another sender or a plug-in's initial state.
    initialize = start and not (sfizz or midi_key_source or item.get("midi_inputs"))
    for label, lane in lanes.items():
        low, high, scale = (-8192, 8191, 8192) if label == "pitch_bend" else (0, 127, 127)
        events = []
        for beat, v, *curve in lane["points"]:
            if not low <= v <= high:
                raise ValueError(f"invalid clip envelope point for {label}")
            events.append([beat, v / scale, *curve])
        points = controllers.setdefault(label, [[0, 0]] if initialize else [])
        if points and start < points[-1][0]:
            raise ValueError("overlapping controller clips")
        if points and start > points[-1][0]:
            points.append([start, points[-1][1]])
        points.extend(clip_points(clip.bounds, lane if "loop" in lane else clip.loop, events))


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
                and math.isfinite(beat) and 0 <= duration < math.inf):
            raise ValueError(f"invalid MIDI event on pitch {pitch}")
        if groove:
            beat, gate, velocity = groove.apply(pitch, beat, duration, velocity, seed, loop_start)
            if duration:
                duration = gate
        extra = (release_velocity,) if release_velocity != 64 or scale is not None else ()
        if scale is not None:
            extra += (scale,)
        note_id = note.get("NoteId")
        if curves := expression.get(note_id):
            extra = (release_velocity, scale, curves)
        lanes[pitch].append((pitch, velocity, beat, duration, probability, deviation, note_id, *extra))
    # Quantized ties favor longer gates, then the later source hit.
    for lane in lanes.values():
        if groove:
            lane.reverse()
        lane.sort(key=lambda n: (n[2], -n[3]) if groove else n[2])

    # Initially tied pitches ascend. Each new hit queues behind those already waiting.
    sequence = count()
    return list(heapq.merge(*(lanes[p] for p in sorted(lanes)), key=lambda n: (n[2], next(sequence))))


def probability_groups(clip):
    if not (groups := clip.findall("Notes/NoteProbabilityGroups/*")):
        return []
    available = {note.get("NoteId") for note in clip.findall("Notes/KeyTracks/*/Notes/MidiNoteEvent")}
    result = []
    for group in groups:
        members = [ref.get("NoteId") for ref in group.findall("Notes/NoteId")]
        if group.tag != "NoteProbabilityGroup" or not members or None in members:
            raise ValueError("invalid probability group")
        if len(set(members) & available) != len(members):
            raise ValueError("invalid or duplicate probability group member")
        available.difference_update(members)
        result.append((members, integer(group, "GroupType", 1), number(group, "Probability", 0, 1)))
    return result


def clip_notes(event, *, include_scale=False, allow_expression=False, grooves=None, seed=0):
    clip = event.node
    if value(clip, "Disabled", "false") == "true":
        return []
    groove = clip_groove(clip, grooves)
    groups = probability_groups(clip)
    if not allow_expression and clip.find("Notes/PerNoteEventStore/EventLists/*") is not None:
        raise ValueError("per-note expression")
    scale = clip_scale(clip) if include_scale else None
    bounds, loop = event.bounds, event.loop
    events = clip_events(clip, groove, loop["loop_start"], scale, seed)
    rng = Random(seed)
    notes = []

    def hit(chance):
        return chance == 1 or rng.random() < chance

    # Pickups whose releases lie beyond the loop are never revisited.
    loop_end = loop["loop_end"] if loop["loop"] else math.inf
    for cursor, position, length in clip_segments(bounds, loop):
        # A group replaces its members' individual chances for this loop pass.
        selected = {}
        for members, play_one, chance in groups:
            play = hit(chance)
            selected.update(dict.fromkeys(members, play and not play_one))
            if play and play_one:
                selected[rng.choice(members)] = True
        for pitch, vel, beat, duration, probability, deviation, note_id, *extra in events:
            offset = beat - position
            # Ignore rounding dust at the exclusive end of a partial loop.
            if offset < -1e-10 or offset >= length - 1e-10:
                continue
            offset = max(0, offset)
            play = selected[note_id] if note_id in selected else hit(probability)
            if not play:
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
    **{tag: macros.fields(tag) for tag in racks.RACKS},
    "LoungeLizard": ELECTRIC_KNOBS,
    "StringStudio": TENSION_KNOBS | tension.MODULATIONS,
    "InstrumentImpulse": racks.IMPULSE_GLOBALS | {f"{name}.{i}": f"{control}.{i}" for i in range(len(racks.PAD_KEYS))
                          for name, control in racks.PAD_LANES.items()},
    "Corpus": physical.CORPUS,
    "Collision": physical.COLLISION,
    "TrackSendHolder": {"Send": "level"},
    "MixerDevice": {"Volume": "level", "Panorama": "pan", "Speaker": ("activator", "BoolEvent")},
    "Mixer": {"CrossFade": "crossfade", "CrossFadeState": ("assignment", "EnumEvent"),
              "Volume": "level", "Pan": "pan", "Speaker": ("speaker", "BoolEvent"),
              "SplitStereoPanL": "left", "SplitStereoPanR": "right"},
}
INSTRUMENT_FIELDS = {
    "UltraAnalog": analog.automation_fields,
    "MultiSampler": sampler.automation_fields,
    "OriginalSimpler": instruments.simpler_fields,
    "Drift": instruments.drift_fields,
    "DrumCell": instruments.drum_fields,
}


def automation_fields(device):
    if device.tag == "Operator":
        free = value(device, "Lfo/LfoRange", "") in ("0", "1")
        return OPERATOR_KNOBS | {"Lfo/LfoRate": "opLfoRate"} if free else OPERATOR_KNOBS
    if read_fields := INSTRUMENT_FIELDS.get(device.tag):
        return read_fields(device)
    for reader in (midi_devices.automation_fields, effect_fields):
        if (fields := reader(device)) is not None:
            return fields
    return AUTOMATION_FIELDS.get(device.tag, {})


def frozen(track):
    return value(track, "Freeze", "false") == "true"


def active_devices(track):
    return () if frozen(track) else track.findall(DEVICES + "*")


def device_owners(track):
    for device in active_devices(track):
        yield device
        if device.tag in racks.RACKS:
            yield from device.iterfind(".//Devices/*")
            yield from device.iterfind(".//MixerDevice")


def automation(track, mappings=None, clips=()):
    """Bind Arrangement and clip envelopes before specializing the signal path."""
    targets = {}
    fields = {}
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
        for field, binding in automation_fields(owner).items():
            parameter = owner.find(field)
            if parameter is None:
                continue
            key, event = binding if isinstance(binding, tuple) else (binding, "FloatEvent")
            fields[parameter] = owner, key, event
            target = parameter.find("AutomationTarget")
            if target is not None:
                targets[target.get("Id")] = fields[parameter]
    # A freeze prints the device chain. Only mixer automation remains live.
    mixer_targets = {n.get("Id") for n in track.iterfind(MIXER + "//AutomationTarget")} if frozen(track) else None
    for envelope in track.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope"):
        events = envelope.findall("Automation/Events/*")
        if not any(float(event.attrib["Time"]) >= 0 for event in events):
            continue
        target = value(envelope, "EnvelopeTarget/PointeeId")
        if mixer_targets is not None and target not in mixer_targets:
            continue
        if target not in targets:
            # Look up the XML path only on failure. Target IDs alone are opaque in Live.
            node = next((n for n in track.iter("AutomationTarget") if n.get("Id") == target), None)
            label = ""
            if node is not None:
                parent = {child: p for p in track.iter() for child in p}
                path = []
                while node is not track:
                    node = parent[node]
                    path.append(node.tag)
                    if node.tag == "Mixer" or (node is not track and parent[node].tag == "Devices"):
                        break
                label = " (" + "/".join(reversed(path)) + ")"
            raise ValueError(f"unsupported track automation target {target}{label}")
        owner, control, expected = targets[target]
        label = f"{owner.tag}/{control}"
        points = [automation_point(event, label, expected) for event in events]
        if control == "assignment" and any(p[1] not in (0, 1, 2) for p in points):
            raise ValueError("invalid crossfader assignment")
        if control == "crossfade" and any(abs(p[1]) > 1 for p in points):
            raise ValueError("invalid crossfader position")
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
    # Device controls must be marked dynamic before parsing the rack and voices.
    # Sequencer targets depend on those voices, so resolve the remainder afterwards.
    mappings.bind(fields, lanes, clips)
    for device in active_devices(track):
        if device.tag in racks.RACKS:
            macros.resolve(device, fields, lanes)
    for device, controls in lanes.items():
        for key, points in controls.items():
            macros.normalize(device.tag, key, points)
    return lanes


def read_sends(track, return_ids, lanes, pre, item):
    """Read each return slot once, including its optional gain envelope."""
    active = []
    seen = set()
    for holder in track.findall(SEND_HOLDERS):
        slot = int(holder.attrib["Id"])
        if not 0 <= slot < len(return_ids):
            raise ValueError(f"unknown return slot {slot}")
        key = return_ids[slot]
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
        active.append(key)
    return active


def read_mixer(track, name, lanes):
    mixer = track.find(MIXER)
    if mixer is None:
        raise ValueError("missing mixer")
    split = integer(mixer, "PanMode", 1)
    level = number(mixer, "Volume", 0, 64)
    item = dict(name=name, id=track.tag + track.get("Id", ""), effects=[], level=level,
                pan=number(mixer, "Pan", -1, 1))
    if split:
        item["split_pan"] = [number(mixer, "SplitStereoPan"+side, -1, 1) for side in "LR"]
    controls = lanes.get(mixer, {}).copy()
    if track.tag in ("MainTrack", "MasterTrack"):
        if "crossfade" in controls:
            item["crossfade"] = controls.pop("crossfade")
        elif mixer.find("CrossFade") is not None and (position := number(mixer, "CrossFade", -1, 1)):
            item["crossfade"] = [[0, position]]
    elif "assignment" in controls:
        item["assignment"] = controls.pop("assignment")
    elif value(mixer, "CrossFadeState", "1") != "1":
        item["assignment"] = [[0, integer(mixer, "CrossFadeState", 2)]]
    if value(mixer, "SoloSink", "false") == "true":
        controls.pop("speaker", None)
    elif "speaker" in controls:
        item["speaker"] = controls.pop("speaker")
    elif value(mixer, "Speaker") == "false":
        item["level"] = 0
        if track.tag == "GroupTrack":
            item["speaker"] = [[0, False]]  # Mute child pre-fader sends too.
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
                 midi_key_source=False, asset_root=None):
    name = item["name"]
    is_midi = "midi" in item

    def read_chain(branch, chain, devices):
        read_devices(branch, chain, path, tempo, errors, lanes, devices=devices, global_groove=global_groove,
                     asset_root=asset_root)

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
                if device.tag == "MidiEffectGroupDevice":
                    destination = "midi"
                # The rack owns its selector and macro lanes.
                device_lanes = {"active": device_lanes["active"]} if device_lanes and "active" in device_lanes else None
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
            elif (parsed := parse_midi(device, tempo, global_groove=global_groove,
                                     automation=device_lanes)) is not None:
                destination = "midi"
            else:
                parsed = (parse_operator_fm(device, tempo, device_lanes or {}, links=lanes.links.get(device))
                          if device.tag == "Operator" and (lanes.has_controllers or device in lanes)
                          else parse_instrument(device, path, tempo, asset_root=asset_root, automation=device_lanes or {}))
                if parsed is None:
                    raise ValueError(f"unsupported {device.tag} or device order")
            if device.tag == "StereoGain" and device_lanes and "bass_mono" in device_lanes:
                parsed["controls"]["bass_hz"] = number(device, "BassMonoFrequency", 50, 500)
            if devices == racks.MIDI_DEVICES and destination != "midi":
                raise ValueError("expected MIDI effects in a MIDI rack")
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
                if device.tag in ("Delay", "FilterDelay"):
                    delay_automation(device, parsed, tempo)
        except (KeyError, ValueError, OSError) as error:
            if enabled:
                errors.append(f"{name}, {device.tag} [{device.get('Id')}] ({label}): {error}")
    if is_midi and devices != racks.MIDI_DEVICES and "instrument" not in item and not midi_key_source:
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


def monitor_mode(track):
    if track.tag in ("AudioTrack", "MidiTrack") and not frozen(track):
        mode = value(track, "DeviceChain/MainSequencer/MonitoringEnum", "1")
        armed = value(track, "DeviceChain/MainSequencer/Recorder/IsArmed", "false") == "true"
        if mode == "0" or mode == "1" and armed:
            return mode


def track_inputs(tracks, detector_ids):
    """Resolve MIDI To and monitored inputs in source order before pruning silent tracks."""
    targets = {f"MidiOut/Track.{t.get('Id')}/TrackIn": t for t in tracks if t.tag == "MidiTrack"}
    modes = {t: monitor_mode(t) for t in tracks}
    inputs, unsupported, senders = defaultdict(list), {}, set()
    taps = {"Midi": ("PreFxOut", "PostFxOut"), "Audio": ("PreFxOut", "PostFxOut", "TrackOut", "PostMixerOut")}
    for track, mode in modes.items():
        if mode is not None:
            kind = track.tag.removesuffix("Track")
            route = value(track, f"DeviceChain/{kind}InputRouting/Target", kind + "In/None")
            # Keep the referenced strip even if this receiver is muted and its tap unused.
            if kind == "Audio" and route.startswith("AudioIn/Track."):
                detector_ids.add(route.split("/")[1].removeprefix("Track."))
            if source := sidechain_track(route, kind + "In", *taps[kind]):
                inputs[track].append(source)
                if kind == "Midi":
                    senders.add(source["track"])
            elif route != kind + "In/None":
                unsupported[track] = route
        if track.tag != "MidiTrack":
            continue
        route = value(track, "DeviceChain/MidiOutputRouting/Target", "")
        if route.startswith("MidiOut/Track."):
            if route not in targets:
                name = value(track, "Name/EffectiveName", track.get("Id"))
                raise ConversionError(f"{name}: unsupported MIDI output {route}")
            key = "MidiTrack" + track.get("Id")
            senders.add(key)
            receiver = targets[route]
            if modes[receiver] is not None:
                inputs[receiver].append({"track": key, "tap": "TrackOut"})
    # MIDI To also works with the receiver set to All Ins.
    for receiver in inputs:
        if unsupported.get(receiver) == "MidiIn/External.All/-1":
            del unsupported[receiver]
    return modes, inputs, unsupported, senders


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
    modes, sources, unsupported, midi_senders = track_inputs(tracks, detector_ids)
    destinations = set()
    for track in [*tracks, main]:
        collect_sidechains(track, detector_ids, midi_key_sources)
        target = value(track, "DeviceChain/AudioOutputRouting/Target", "")
        if track is not main and target.startswith("AudioOut/Track."):
            destinations.add(target.split("/")[1].removeprefix("Track."))
    unvisited = {"ReturnTrack" + t.attrib["Id"]: t for t in tracks if t.tag == "ReturnTrack"}
    return_ids = list(unvisited)
    song = {"tempo": tempo, "end": 0, "tracks": []}
    returns = {}
    tuning_system = live.find("TuningSystems/TuningSystem")
    tuning = None
    errors = []
    if len(track_names) != len(tracks):
        errors.append("duplicate track ID")
    has_arrangement_clip = False
    pre = {elem.get("Id") for elem in live.findall("SendsPre/*") if elem.get("Value") == "true"}
    # Enqueue reachable returns once, even when a send points to an earlier slot.
    pending = deque(t for t in [*tracks, main] if t.tag != "ReturnTrack")
    while pending:
        track = pending.popleft()
        name = value(track, "Name/EffectiveName", track.tag)
        kind = {"MidiTrack": "Midi", "AudioTrack": "Audio"}.get(track.tag)
        is_midi = kind == "Midi"
        is_frozen = frozen(track)
        try:
            events = track.findall("DeviceChain/MainSequencer/*/ArrangerAutomation/Events/*") if kind else ()
            recordings = []
            if is_frozen:
                freeze_path = "DeviceChain/FreezeSequencer/Sample/ArrangerAutomation/Events/AudioClip"
                recordings = [c for c in track.iterfind(freeze_path) if value(c, "Disabled", "false") != "true"]
            has_arrangement_clip |= bool(events or recordings)
            clips = []
            for clip in events:
                try:
                    if clip.tag != kind + "Clip":
                        raise ValueError(f"unsupported {track.tag} event {clip.tag}")
                    event = ArrangementClip(clip)
                except ValueError as error:
                    errors.append(_clip_error(name, clip, error))
                    continue
                song["end"] = max(song["end"], event.bounds[1])  # Disabled clips also set the render length.
                if value(clip, "Disabled", "false") != "true":
                    clips.append(event)
            # Equal-start MIDI clips retain their original Arrangement order.
            clips.sort(key=lambda c: c.bounds[0] if is_midi else c.bounds)
            inputs = sources.get(track)
            if is_midi and inputs and modes[track] == "0":
                clips.clear()  # Only armed Auto MIDI layers the input with local clips.
            # Only a saved mute requires reading activator automation before pruning empty tracks.
            muted = (value(track, MIXER + "/Speaker", "true") == "false"
                     and value(track, MIXER + "/SoloSink", "false") != "true")
            lanes = automation(track, mappings, clips) if muted else None
            if muted and "speaker" in lanes.get(track.find(MIXER), {}):
                muted = False
            detector_source = track.get("Id") in detector_ids
            key = track.tag + track.get("Id", "")
            sender = key in midi_senders
            midi_key_source = sender or key in midi_key_sources
            audible = not muted or detector_source
            receiving = track.get("Id") in destinations
            if (audible or receiving or sender) and track in unsupported:
                route = unsupported[track]
                source = route.removeprefix(kind + "In/Track.").split("/")[0]
                origin = f" from {track_names[source]}" if source in track_names else ""
                label = "MIDI" if is_midi else "audio"
                raise ValueError(f"active monitored {label} input {route}{origin}")
            incoming = inputs[0] if inputs and not is_midi and (audible or receiving) else None
            bus = track.tag == "GroupTrack"
            if kind == "Audio" and not is_frozen and (incoming or receiving):
                if modes[track] is None:
                    raise ValueError("routed audio destination requires input monitoring")
                bus = True
                clips.clear()
            if kind and not (bus or clips or inputs or detector_source or midi_key_source or recordings
                             or any(device in mappings.sources for device in device_owners(track))):
                continue
            if lanes is None:
                lanes = automation(track, mappings, clips)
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
                active_sends = read_sends(track, return_ids, lanes, pre, item) if not muted else ()
                if not (destination or bus or active_sends or detector_source or midi_key_source):
                    continue
                for key in active_sends:
                    if key in unvisited:
                        pending.append(unvisited.pop(key))
            if kind or bus:
                song["tracks"].append(item)
                if is_frozen:
                    item["audio_clips"] = freeze_clips(recordings, path, tempo)
                    item["frozen"] = True
                    if not events:
                        song["end"] = max(song["end"], item["audio_clips"][-1]["end"])
                    continue
                if bus:
                    item["bus"] = True
                    if incoming:
                        item["audio_input"] = incoming
                elif is_midi:
                    item.update(midi=[], notes=[])
                    if inputs:
                        item["midi_inputs"] = inputs
                        lanes.has_controllers = True
                    if muted and sender:
                        item["midi_muted"] = True
                else:
                    item["audio_clips"] = []
            elif track is main:
                song["main"] = item
            else:
                returns[item["id"]] = item
            read_devices(track, item, path, tempo, errors, lanes, global_groove=global_groove,
                         midi_key_source=midi_key_source, asset_root=asset_root)
            # Saved sidechain routes identify a track number without its type.
            strips = list(rack_strips(item))
            effects = [fx for strip in strips for fx in strip["effects"]]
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
            include_scale = sender or is_midi and any(
                device["enabled"] and (device.get("use_current_scale") or "use_current_scale" in device.get("automation", {}))
                for strip in strips for device in strip.get("midi", ())
            )
            kinds = {p["kind"] for p in rack_instruments(strips)}
            targets = midi_targets(track, kinds, strips, routed=sender) if is_midi else clip_targets(track, AUDIO_ENVELOPES)
            for clip in clips:
                try:
                    envelopes = clip.sequencer_lanes(targets)
                    clip_seed = f"{seed}:{item['id']}:{clip.node.get('Id')}:{clip.bounds[0]}"
                    if is_midi:
                        add_controller_lanes(item, clip, envelopes, kinds, midi_key_source=midi_key_source)
                        item["notes"].extend(clip_notes(clip, include_scale=include_scale, grooves=grooves,
                                                       allow_expression=kinds == {"sampler"}, seed=clip_seed))
                    else:
                        append_audio_clip(item["audio_clips"], clip, envelopes, path, tempo, grooves, clip_seed)
                except (ValueError, OSError) as error:
                    errors.append(_clip_error(name, clip.node, error))
            if is_midi:
                item["notes"].sort(key=lambda n: n[2])
        except (ValueError, KeyError) as error:
            errors.append(f"{name}: {error}")
    # Restore Live's summation and stem order after following the send graph.
    song["returns"] = [returns[key] for key in return_ids if key in returns]
    if any(t.get("assignment") for t in [*song["tracks"], *song["returns"]]):
        song["crossfade_curve"] = integer(live, "CrossfadeCurve", 6)
    if solos := [t.tag + t.get("Id") for t in tracks if value(t, MIXER + "/SoloSink", "false") == "true"]:
        song["solo"] = solos
        song["solo_in_place"] = value(live, "SoloInPlace", "true") == "true"
    if not has_arrangement_clip:
        errors.append("no Arrangement audio or MIDI clips")
    if errors:
        raise ConversionError("\n".join(errors))
    try:
        if mappings.sources:
            mappings.check(song)
        routing_plan(song)
        end = song["end"]
        routing = MidiRouting(song["tracks"], tempo, end, 48000, end, solo=song.get("solo", ()))
        for item in song["tracks"]:
            instrument = item.get("instrument")
            if instrument and instrument["enabled"]:
                try:
                    notes, _ = routing.performance(item)
                    validate_instrument_notes(instrument, notes, tempo, end_beat=end)
                except ValueError as error:
                    errors.append(f"{item['name']}: {error}")
    except ValueError as error:
        raise ConversionError(str(error)) from error
    if errors:
        raise ConversionError("\n".join(errors))
    return song


def copy_runtime(project, kinds):
    """Bundle the Faust programs used by this Set and their local libraries."""
    runtime = Path(__file__).with_name("runtime")
    available = {path.name for path in runtime.iterdir() if path.suffix in (".dsp", ".lib")}
    pending = {kind + ".dsp" for kind in kinds}
    if EXTERNAL_BYPASS.intersection(kinds):
        pending.add("effect_bypass.lib")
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
    parser.add_argument("--seed", type=int, default=0, help="seed for clip and Modulator randomness")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_options(parser)
    parser.add_argument("--asset-root", type=Path, help="root directory of an external SFZ library")
    args = parser.parse_args()
    try:
        convert(args.set, args.output, asset_root=args.asset_root, seed=args.seed)
    except (ValueError, OSError, ET.ParseError, EOFError, KeyError) as error:
        parser.exit(1, f"{error}\n")
