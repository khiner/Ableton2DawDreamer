"""Parse Live's five-voice Resonators audio effect."""

import math

from .live_xml import Parameter, automation_targets, read_controls, flag, integer, number


NOTE_RANGE = (12, 84)
PITCH_RANGE = 24


PARAMETERS = dict(
    active=Parameter("On", flag),
    filter_on=Parameter("InFilterOn", flag),
    filter_mode=Parameter("InFilterMode", integer, 3),
    filter_hz=Parameter("InFilterFreq", number, 50, 8000),
    mode=Parameter("ResMode", flag),
    constant=Parameter("ResConst", flag),
    decay=Parameter("ResDecay", number, 0, 100),
    color=Parameter("ResColor", number, 0, 100),
    width=Parameter("Width", number, 0, 1),
    wet=Parameter("DryWet", number, 0, 1),
    gain_db=Parameter("GlobalGain", number, -15, 15),
    note=Parameter("ResNote", number, *NOTE_RANGE),
)
SCALE_PARAMETERS = dict(use_scale=Parameter("UseCurrentScale", flag),
                        note_degree=Parameter("ResNoteScaleDegrees", number, -21, 21))
for i in range(1, 6):
    PARAMETERS[f"on{i}"] = Parameter(f"ResOn{i}", flag)
    PARAMETERS[f"gain{i}"] = Parameter(f"ResGain{i}", number, 0, 2)
    PARAMETERS[f"tune{i}"] = Parameter(f"ResTune{i}", number, -50, 50)
    if i > 1:
        PARAMETERS[f"pitch{i}"] = Parameter(f"ResPitch{i}", number, -PITCH_RANGE, PITCH_RANGE)
        SCALE_PARAMETERS[f"pitch_degree{i}"] = Parameter(f"ResPitchScaleDegrees{i}", number, -21, 21)
AUTOMATION = automation_targets(PARAMETERS | SCALE_PARAMETERS)


def parse_effect(dev, tempo):
    controls = read_controls(dev, PARAMETERS)
    if dev.find("UseCurrentScale") is not None:
        controls.update(read_controls(dev, SCALE_PARAMETERS))
    return {"kind": "resonators", "controls": controls}


def resonator_scale_lanes(fallback, clips):
    changes = {0: fallback}
    previous_end, previous = 0, None
    for start, end, context in clips:
        if end <= start:
            continue
        if start < previous_end:
            if context != previous:
                raise ValueError("overlapping clips have different Resonators scales")
            if end <= previous_end:
                continue
            changes.pop(previous_end)
        else:
            changes[start] = context
        changes[end] = fallback
        previous_end, previous = end, context

    lanes = {"scale_root": [], "scale_mask": []}
    for beat, scope in sorted(changes.items()):
        root, intervals = scope or (0, ())
        for lane, setting in zip(lanes.values(), (root, sum(1 << interval for interval in intervals))):
            if not lane or lane[-1][1] != setting:
                lane.append([beat, setting])
    return lanes


def resonator_tuning(system):
    """Encode the Set's periodic tuning as MIDI-equivalent pitches."""
    notes = [number(note, "Cents") for note in system.findall("NoteTunings/NoteTuning")]
    if not notes:
        raise ValueError("Resonators Set tuning has no notes")
    period = number(system, "PseudoOctaveInCents")
    if period <= 0:
        raise ValueError("Resonators Set tuning requires a positive period")

    def pitch_index(prefix):
        octave = integer(system, prefix + "Octave", math.inf, low=-math.inf)
        degree = integer(system, prefix + "NoteIndexWithinOctave", len(notes) - 1)
        return octave * len(notes) + degree

    octave, degree = divmod(pitch_index("ReferencePitch/"), len(notes))
    low, high = (pitch_index("AllowedNoteRange/" + end) for end in ("Min", "Max"))
    if low > high:
        raise ValueError("inverted Resonators Set tuning range")
    frequency = number(system, "ReferencePitch/FrequencyInHz")
    if frequency <= 0:
        raise ValueError("Resonators Set tuning requires a positive reference frequency")
    reference = 69 + 12 * (math.log2(frequency) - math.log2(440))
    first, last = NOTE_RANGE[0] - PITCH_RANGE, NOTE_RANGE[1] + PITCH_RANGE
    steps = (divmod(min(high, max(low, note)), len(notes)) for note in range(first, last + 1))
    pitches = [reference + ((key_octave - octave) * period + notes[step] - notes[degree]) / 100
               for key_octave, step in steps]
    return {"first": first, "pitches": pitches}
