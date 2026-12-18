"""Decode Live 12 MIDI effect profiles into editable JSON settings."""

from .live_xml import flag, integer, number, value
from .runtime.midi_controls import CLIP_SCALES, MENUS, SWITCHES, integral, resolve_timing
from .runtime.parameters import DIVISORS


TYPES = {
    "MidiPitcher": "pitch", "MidiVelocity": "velocity", "MidiScale": "scale",
    "MidiChord": "chord", "MidiNoteLength": "note_length", "MidiRandom": "random",
    "MidiArpeggiator": "arpeggiator",
}


NOTE_ECHO_PATCH = "Devices/MIDI Effects/Note Echo/Ableton Folder Info/Note Echo.amxd"


def is_stock_note_echo(dev):
    if dev.tag != "MxDeviceMidiEffect":
        return False
    ref = dev.find("PatchSlot/Value/MxPatchRef/FileRef")
    return ref is not None and all(value(ref, key, "") == expected for key, expected in (
        ("RelativePathType", "7"), ("RelativePath", NOTE_ECHO_PATCH), ("Type", "2"),
        ("OriginalFileSize", "295446"), ("OriginalCrc", "59764"),
    ))


# One saved domain for the manual knob, its Arrangement lane and rack mappings.
_RANGE = dict(lowest=("Lowest", 0, 127), range=("Range", 0, 127))
_CLOCK = dict(sync="SyncState", gate=("Gate", 1, 200))
_CONTROLS = {
    "pitch": dict(_RANGE, range_mode="RangeMode", semitones=("Pitch", -128, 128),
                  degrees=("PitchScaleDegrees", -128, 128)),
    "velocity": dict(_RANGE, mode="Mode", operation="Operation", random=("Random", 0, 64),
                     drive=("Drive", -1, 1), compand=("Compand", -1, 1),
                     low=("MinOut", 1, 127), high=("MaxOut", 1, 127)),
    "scale": dict(_RANGE, range=("Range", 0, 128), transpose=("Transpose", -36, 36),
                  fold="Fold", base=("Base", 0, 11),
                  **{f"mapping.{i}": (f"Mapping.{i}", -1, 12) for i in range(12)}),
    "chord": dict(strum_ms=("Strum", -400, 400), tension=("StrumTension", -100, 100),
                  crescendo=("StrumCrescendo", -100, 100),
                  **{f"{key}.{i}": (f"{field}{i}", low, high) for i in range(1, 7)
                     for key, field, low, high in (("shift", "Shift", -36, 36),
                                                   ("degrees", "ShiftScaleDegrees", -36, 36),
                                                   ("gain", "Velocity", .009999999, 2),
                                                   ("chance", "Chance", 0, 1))}),
    "random": dict(alternate="Alternate", chance=("Chance", 0, 1), sign="Sign",
                   choices=("Choices", 1, 24), interval=("Scale", 1, 24)),
    "note_length": dict(_CLOCK, note_off="Mode", latch="Latch", balance=("Balance", 0, 100),
                        decay_ms=("DecayTime", 1, 60000), key_scale=("DecayKeyScale", -1, 1),
                        rate_index=("SyncedLength", 0, 12), milliseconds=("TimeLength", 10, 60000)),
    "arpeggiator": dict(_CLOCK, transpose_mode="TransposeMode", transpose_key=("TransposeKey", 0, 11),
                        swing_beats="Groove", retrigger="Retrigger", reset_index=("RetriggerInterval", 0, 15),
                        hold="Hold", velocity_on="VelocitySwitch", velocity_target=("VelocityTarget", 0, 127),
                        velocity_decay_ms=("VelocityDecay", 1, 60000), retrigger_velocity="RetriggerVelocity",
                        direction="Mode", offset=("PatternOffset", -8, 127), repeats=("RepeatCount", 0, 127),
                        steps=("TransposeSteps", 0, 8), distance=("TransposeDistance", -48, 48),
                        rate_index=("SyncedRate", 0, 16), milliseconds=("FreeRate", 1, 60000)),
    "note_echo": dict(mute="Thru/Mute", pitch=("Pitch", -12, 12), delay_gain=("Feed Delay", 0, 100),
                      feedback=("Feedback", 0, 100), sync="Delay Mode", division="Beat Division",
                      sync_offset=("Beat Offset Percentage", -33.330002, 33.330002),
                      milliseconds=("Ms Delay", 1, 2000)),
}
for _kind in ("pitch", "scale", "chord", "random", "arpeggiator"):
    _CONTROLS[_kind]["use_current_scale"] = "UseCurrentScale"


def _name(spec):
    return spec if isinstance(spec, str) else spec[0]


def automation_fields(dev):
    kind = TYPES.get(dev.tag)
    if not kind and not is_stock_note_echo(dev):
        return None
    fields = {"On": ("active", "BoolEvent")}
    if kind:
        for key, spec in _CONTROLS[kind].items():
            event = "BoolEvent" if key in SWITCHES else "EnumEvent" if key in MENUS else "FloatEvent"
            fields[_name(spec)] = key, event
    else:
        # Max parameter IDs and ordering can vary. Match the verified patch by name.
        controls = {_name(spec): key for key, spec in _CONTROLS["note_echo"].items()}
        for node in dev.findall("ParameterList/ParameterList/*"):
            if key := controls.get(value(node, "Name")):
                path = f"ParameterList/ParameterList/*[@Id='{node.get('Id')}']/Timeable"
                fields[path] = key, "EnumEvent" if node.tag == "MxDEnumParameter" else "FloatEvent"
    return fields


def _echo_parameters(dev):
    parameters = {}
    for parameter in dev.findall("ParameterList/ParameterList/*"):
        name = value(parameter, "Name")
        if name in parameters:
            raise ValueError(f"duplicate Note Echo parameter {name}")
        parameters[name] = parameter
    if "MPE On" not in parameters:
        raise ValueError("missing Note Echo parameter MPE On")
    if integer(parameters["MPE On"], "Timeable", 1) or any(
        value(dev, key, "false") == "true" for key in ("MpeEnabled", "MpeTuningEnabled")
    ):
        raise ValueError("Note Echo MPE is unsupported")
    return parameters


def parse_midi(dev, tempo, *, global_groove=0, automation=None):
    """Decode the selected controls and the alternatives reachable by automation."""
    kind = TYPES.get(dev.tag)
    if kind is None:
        if not is_stock_note_echo(dev):
            return None
        kind = "note_echo"
    lanes = automation or {}
    result = {"type": kind, "enabled": bool(flag(dev, "On")) or "active" in lanes}
    if not result["enabled"]:
        return result
    echo = _echo_parameters(dev) if kind == "note_echo" else None
    divisors = DIVISORS.get(dev.tag, {})
    controls = _CONTROLS[kind]

    def read(key):
        spec = controls[key]
        name = _name(spec)
        node, path = dev, name
        if echo is not None:
            if name not in echo:
                raise ValueError(f"missing Note Echo parameter {name}")
            node, path = echo[name], "Timeable"
        if key in SWITCHES and echo is None:
            return bool(flag(node, path))
        low, high = (0, len(MENUS.get(key, (0, 1)))-1) if isinstance(spec, str) else spec[1:]
        divisor = divisors.get(key, 1)
        for _, setting, *_ in lanes.get(key, ()):
            if not low/divisor <= setting <= high/divisor:
                raise ValueError(f"invalid automation for {dev.tag}/{name}: {setting:g}")
        if isinstance(spec, str) or integral(key):
            setting = integer(node, path, high, low=low)
            if key in MENUS:
                setting = MENUS[key][setting]
            elif key in SWITCHES:
                setting = bool(setting)
        else:
            setting = number(node, path, low, high) / divisor
        return setting

    # Presets can omit inactive controls. A moving switch needs both branches.
    unused = set()
    for switch, on, off in (
        ("sync", {"rate_index", "division", "sync_offset"}, {"milliseconds"}),
        ("velocity_on", {"velocity_target", "velocity_decay_ms", "retrigger_velocity"}, set()),
        ("note_off", {"balance", "decay_ms", "key_scale"}, set()),
        ("use_current_scale", {"degrees"}, set()),
    ):
        if switch in controls:
            result[switch] = read(switch)
            if switch not in lanes:
                unused.update(off if result[switch] else on)
    for key in controls:
        if key not in result and (key not in unused or key in lanes):
            result[key] = read(key)

    if kind in ("velocity", "random", "chord", "arpeggiator"):
        result["seed"] = 0
    if kind == "scale":
        result["mapping"] = [result.pop(f"mapping.{i}") for i in range(12)]
    if kind == "chord":
        voices = []
        changing = "use_current_scale" in lanes or any("." in k for k in lanes)
        degrees = [result.pop(f"degrees.{i}") for i in range(1, 7)]
        if "use_current_scale" in lanes:
            result["scale_shifts"] = degrees
        for i in range(1, 7):
            shift, gain, chance = (result.pop(f"{k}.{i}") for k in ("shift", "gain", "chance"))
            if result["use_current_scale"] and "use_current_scale" not in lanes:
                shift = degrees[i-1]
            if shift or changing:
                voices.append([shift, gain, chance] if chance != 1 else [shift, gain])
        result["voices"] = voices
    if kind in ("note_length", "arpeggiator", "note_echo"):
        resolve_timing(result)
        division = "division" if kind == "note_echo" else "rate_index"
        result.pop(division, None)
        if division not in lanes:
            del result["sync"]
    if kind == "arpeggiator":
        if not lanes.keys() & {"transpose_key", "transpose_mode", "use_current_scale"}:
            del result["transpose_mode"], result["transpose_key"]
        if result["swing_beats"] or "swing_beats" in lanes:
            if not 0 <= global_groove <= 131.25:
                raise ValueError("invalid Global Groove Amount")
            result["swing_amount"] = global_groove / 100
        else:
            del result["swing_beats"]
        if not lanes.keys() & {"retrigger", "reset_index"}:
            del result["retrigger"], result["reset_index"]
        if "velocity_target" not in lanes:
            del result["velocity_on"]
    return result
