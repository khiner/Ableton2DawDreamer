"""Decode the static Live 12 MIDI effect profiles into editable JSON settings."""
from functools import partial

from .live_xml import DELAY_SIXTEENTHS, flag, integer, number, value


TYPES = {
    "MidiPitcher": "pitch", "MidiVelocity": "velocity", "MidiScale": "scale",
    "MidiChord": "chord", "MidiNoteLength": "note_length", "MidiRandom": "random",
    "MidiArpeggiator": "arpeggiator",
}


CLIP_SCALES = {
    "0": (0, 2, 4, 5, 7, 9, 11),  # Major
    "1": (0, 2, 3, 5, 7, 8, 10),  # Minor
    "2": (0, 2, 3, 5, 7, 9, 10),  # Dorian
    "3": (0, 2, 4, 5, 7, 9, 10),  # Mixolydian
    "4": (0, 2, 4, 6, 7, 9, 11),  # Lydian
    "5": (0, 1, 3, 5, 7, 8, 10),  # Phrygian
    "6": (0, 1, 3, 5, 6, 8, 10),  # Locrian
    "7": (0, 2, 4, 6, 8, 10),  # Whole Tone
    "8": (0, 1, 3, 4, 6, 7, 9, 10),  # Half-Whole Diminished
    "9": (0, 2, 3, 5, 6, 8, 9, 11),  # Whole-Half Diminished
    "10": (0, 3, 5, 6, 7, 10),  # Minor Blues
    "11": (0, 3, 5, 7, 10),  # Minor Pentatonic
    "12": (0, 2, 4, 7, 9),  # Major Pentatonic
    "13": (0, 2, 3, 5, 7, 8, 11),  # Harmonic Minor
    "14": (0, 2, 4, 5, 7, 8, 11),  # Harmonic Major
    "15": (0, 2, 3, 6, 7, 9, 10),  # Dorian #4
    "16": (0, 1, 4, 5, 7, 8, 10),  # Phrygian Dominant
    "17": (0, 2, 3, 5, 7, 9, 11),  # Melodic Minor
    "18": (0, 2, 4, 6, 8, 9, 11),  # Lydian Augmented
    "19": (0, 2, 4, 6, 7, 9, 10),  # Lydian Dominant
    "20": (0, 1, 3, 4, 6, 8, 10),  # Super Locrian
    "21": (0, 1, 3, 4, 5, 6, 8, 10),  # 8-Tone Spanish
    "22": (0, 1, 4, 5, 7, 8, 11),  # Bhairav
    "23": (0, 2, 3, 6, 7, 8, 11),  # Hungarian Minor
    "24": (0, 2, 3, 7, 8),  # Hirajoshi
    "25": (0, 1, 5, 7, 10),  # In-Sen
    "26": (0, 1, 5, 6, 10),  # Iwato
    "27": (0, 2, 3, 7, 9),  # Kumoi
    "28": (0, 1, 3, 7, 8),  # Pelog Selisir
    "29": (0, 1, 5, 7, 8),  # Pelog Tembung
    "30": (0, 2, 3, 4, 6, 7, 8, 10, 11),  # Messiaen 3
    "31": (0, 1, 2, 5, 6, 7, 8, 11),  # Messiaen 4
    "32": (0, 1, 5, 6, 7, 11),  # Messiaen 5
    "33": (0, 2, 4, 5, 6, 8, 10, 11),  # Messiaen 6
    "34": (0, 1, 2, 3, 5, 6, 7, 8, 9, 11),  # Messiaen 7
}

ARP_RATES = (1/32, 1/24, 1/16, 1/12, 1/8, 1/6, 1/4, 1/3, 1/2, 2/3, 1, 4/3, 2, 4)
NOTE_LENGTH_RATES = (0, *ARP_RATES[2:11])

NOTE_ECHO_PATCH = "Devices/MIDI Effects/Note Echo/Ableton Folder Info/Note Echo.amxd"


def is_stock_note_echo(dev):
    if dev.tag != "MxDeviceMidiEffect":
        return False
    ref = dev.find("PatchSlot/Value/MxPatchRef/FileRef")
    return ref is not None and all(value(ref, key, "") == expected for key, expected in (
        ("RelativePathType", "7"), ("RelativePath", NOTE_ECHO_PATCH), ("Type", "2"),
        ("OriginalFileSize", "295446"), ("OriginalCrc", "59764"),
    ))


def _parse_note_echo(dev, result):
    parameters = {}
    for parameter in dev.findall("ParameterList/ParameterList/*"):
        name = value(parameter, "Name")
        if name in parameters:
            raise ValueError(f"duplicate Note Echo parameter {name}")
        parameters[name] = parameter

    def control(name, low, high, *, whole=False):
        if name not in parameters:
            raise ValueError(f"missing Note Echo parameter {name}")
        parameter = parameters[name]
        if whole:
            return integer(parameter, "Timeable", high, low=low)
        return number(parameter, "Timeable", low, high)

    if control("MPE On", 0, 1, whole=True) or any(
        value(dev, key, "false") == "true" for key in ("MpeEnabled", "MpeTuningEnabled")
    ):
        raise ValueError("Note Echo MPE is unsupported")
    result.update(
        mute=bool(control("Thru/Mute", 0, 1, whole=True)),
        pitch=control("Pitch", -12, 12, whole=True),
        delay_gain=control("Feed Delay", 0, 100) / 100,
        feedback=control("Feedback", 0, 100) / 100,
    )
    if control("Delay Mode", 0, 1, whole=True):
        division = control("Beat Division", 0, len(DELAY_SIXTEENTHS) - 1, whole=True)
        result.update(sixteenths=DELAY_SIXTEENTHS[division],
                      sync_offset=control("Beat Offset Percentage", -33.330002, 33.330002) / 100)
    else:
        result["milliseconds"] = control("Ms Delay", 1, 2000)
    return result


def parse_midi(dev, tempo, *, global_groove=0):
    """Return None for other device classes and raise ValueError for unsupported settings."""
    kind = TYPES.get(dev.tag)
    if kind is None:
        if not is_stock_note_echo(dev):
            return None
        kind = "note_echo"
    result = {"type": kind, "enabled": bool(flag(dev, "On"))}
    if not result["enabled"]:
        return result
    if kind == "note_echo":
        return _parse_note_echo(dev, result)

    def choice(key, options):
        saved = value(dev, key)
        allowed = tuple(map(str, range(len(options))))
        if saved not in allowed:
            raise ValueError(f"{dev.tag}/{key} = {saved} (requires one of {allowed})")
        return options[int(saved)]

    numeric = partial(number, dev)
    whole = partial(integer, dev)
    enabled = partial(flag, dev)

    if kind in ("pitch", "scale", "chord", "random", "arpeggiator"):
        result["use_current_scale"] = bool(enabled("UseCurrentScale"))
    if kind in ("velocity", "random", "chord", "arpeggiator"):
        result["seed"] = 0
    if kind in ("pitch", "scale", "velocity"):
        result.update(lowest=whole("Lowest", 127), range=whole("Range", 128 if kind == "scale" else 127))
    if kind == "pitch":
        result["range_mode"] = choice("RangeMode", ("block", "fold", "limit"))
        if result["use_current_scale"]:
            result["degrees"] = whole("PitchScaleDegrees", 128, low=-128)
        result["semitones"] = whole("Pitch", 128, low=-128)
    elif kind == "velocity":
        result.update(mode=choice("Mode", ("clip", "gate", "fixed")),
                      operation=choice("Operation", ("attack", "release", "both")),
                      random=whole("Random", 64),
                      drive=numeric("Drive", -1, 1), compand=numeric("Compand", -1, 1),
                      low=whole("MinOut", 127, low=1), high=whole("MaxOut", 127, low=1))
    elif kind == "scale":
        result.update(transpose=whole("Transpose", 36, low=-36),
                      fold=bool(enabled("Fold")),
                      base=whole("Base", 11),
                      mapping=[whole(f"Mapping.{i}", 12, low=-1) for i in range(12)])
    elif kind == "chord":
        result.update(strum_ms=numeric("Strum", -400, 400),
                      tension=numeric("StrumTension", -100, 100) / 100,
                      crescendo=numeric("StrumCrescendo", -100, 100) / 100, voices=[])
        shift_key = "ShiftScaleDegrees" if result["use_current_scale"] else "Shift"
        for i in range(1, 7):
            shift = whole(f"{shift_key}{i}", 36, low=-36)
            if shift:
                gain = numeric(f"Velocity{i}", 0.009999999, 2)
                chance = numeric(f"Chance{i}", 0, 1)
                result["voices"].append([shift, gain, chance] if chance != 1 else [shift, gain])
    elif kind == "note_length":
        result.update(note_off=bool(enabled("Mode")), latch=bool(enabled("Latch")))
        if result["note_off"]:
            result.update(balance=numeric("Balance", 0, 100) / 100,
                          decay_ms=numeric("DecayTime", 1, 60000),
                          key_scale=numeric("DecayKeyScale", -1, 1))
    elif kind == "random":
        result.update(alternate=bool(enabled("Alternate")),
                      chance=numeric("Chance", 0, 1), sign=choice("Sign", range(3)),
                      choices=whole("Choices", 24, low=1), interval=whole("Scale", 24, low=1))
    else:
        if not result["use_current_scale"] and (mode := whole("TransposeMode", len(CLIP_SCALES))):
            result["transpose_scale"] = (whole("TransposeKey", 11), CLIP_SCALES[str(mode - 1)])
        groove = choice("Groove", (0, 0.5, 0.25, 0.125))
        if groove:
            if not 0 <= global_groove <= 131.25:
                raise ValueError("invalid Global Groove Amount")
            result.update(swing_beats=groove,
                          swing_amount=global_groove / 100)
        retrigger = choice("Retrigger", range(3))
        if retrigger == 2:
            intervals = (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5, 6, 8, 12, 16)
            result["retrigger_beats"] = intervals[min(14, whole("RetriggerInterval", 15))]
        result["hold"] = bool(enabled("Hold"))
        if enabled("VelocitySwitch"):
            result.update(velocity_target=whole("VelocityTarget", 127),
                          velocity_decay_ms=numeric("VelocityDecay", 1, 60000),
                          retrigger_velocity=bool(enabled("RetriggerVelocity")))
        styles = ("up", "down", "up_down", "down_up", "up_and_down", "down_and_up",
                  "converge", "diverge", "converge_diverge", "pinky_up", "pinky_bounce",
                  "thumb_up", "thumb_bounce", "played", "chord", "random", "random_other",
                  "random_once", "up")
        result.update(direction=choice("Mode", styles),
                      offset=whole("PatternOffset", 127),
                      repeats=whole("RepeatCount", 127),
                      retrigger_note=retrigger == 1,
                      steps=whole("TransposeSteps", 8),
                      distance=whole("TransposeDistance", 48, low=-48))
    if kind in ("note_length", "arpeggiator"):
        result["gate"] = numeric("Gate", 1, 200) / 100
        if enabled("SyncState"):
            key, maximum, rates = (("SyncedLength", 12, NOTE_LENGTH_RATES) if kind == "note_length"
                                   else ("SyncedRate", 16, ARP_RATES))
            result["beats"] = rates[min(len(rates) - 1, whole(key, maximum))]
        else:
            key, minimum = ("TimeLength", 10) if kind == "note_length" else ("FreeRate", 1)
            result["milliseconds"] = numeric(key, minimum, 60000)
    return result
