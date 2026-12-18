"""Read MIDI device controls at note, clock and feedback events."""
from itertools import pairwise
import math

from .parameters import DELAY_SIXTEENTHS, ModulationLane, cubic, envelope_value, logarithmic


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

ARP_STYLES = ("up", "down", "up_down", "down_up", "up_and_down", "down_and_up",
              "converge", "diverge", "converge_diverge", "pinky_up", "pinky_bounce",
              "thumb_up", "thumb_bounce", "played", "chord", "random", "random_other",
              "random_once", "up")
RETRIGGER_BEATS = (.25, .5, .75, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5, 6, 8, 12, 16, 16)
MENUS = {
    "range_mode": ("block", "fold", "limit"),
    "mode": ("clip", "gate", "fixed"),
    "operation": ("attack", "release", "both"),
    "sign": range(3),
    "direction": ARP_STYLES,
    "swing_beats": (0, .5, .25, .125),
    "retrigger": range(3),
    "transpose_mode": range(len(CLIP_SCALES)+1),
    "division": DELAY_SIXTEENTHS,
}
SWITCHES = {"active", "use_current_scale", "alternate", "fold", "sync", "latch", "note_off",
            "hold", "velocity_on", "retrigger_velocity", "mute"}
INTEGERS = {"lowest", "range", "semitones", "degrees", "random", "low", "high", "transpose", "base",
            "choices", "interval", "offset", "steps", "distance", "repeats", "velocity_target",
            "transpose_key", "pitch", "rate_index", "reset_index"}


def integral(key):
    return key in INTEGERS or key.startswith(("shift.", "degrees.", "mapping."))


# Distances are measured in knob travel. The control clock advances by
# one thousandth of full travel per update, at least 200 frames apart.
_TRAVEL = {"semitones": 256, "degrees": 256, "shift": 72, "transpose": 72,
           "low": 127, "high": 127, "gate": 1.99, "balance": 1, "gain": 1.99,
           "strum_ms": 40, "decay_ms": math.log(60000), "velocity_decay_ms": math.log(60000)}


def _travel(kind, key):
    if kind == "note_echo":
        return {"pitch": 24, "milliseconds": 1999}.get(key)
    if key == "rate_index":
        return 13 if kind == "arpeggiator" else 9
    if key == "milliseconds":
        return math.log(100 if kind == "arpeggiator" else 6000)
    return _TRAVEL.get("shift" if key.startswith("degrees.") else key.partition(".")[0])


def _segments(points):
    # Live restarts its linear control clock on each of 16 equal
    # subdivisions of the Bezier parameter (not of elapsed time).
    yield points[0][:2]
    for (start, a, *curve), (end, b, *_) in pairwise(points):
        if curve and end > start and a != b:
            x1, y1, x2, y2 = curve[0]
            for i in range(1, 16):
                yield start + (end-start)*cubic(i/16, x1, x2), a + (b-a)*cubic(i/16, y1, y2)
        yield end, b


class _ControlSteps(list):
    """Sampled knob values held until the next clock update."""


def _sample_lane(kind, key, points, frames_per_beat):
    if isinstance(points, ModulationLane) or not (travel := _travel(kind, key)):
        return points
    echo = kind == "note_echo"
    if echo:
        # Max interpolates between rounded control samples. Ms Delay
        # uses the 128-step float range and Pitch uses the integer clock.
        def value(v):
            return math.floor(v + .5)
    elif logarithmic(kind, key):
        points = [(t, math.log(v), *c) for t, v, *c in points]
        value = math.exp
    elif key == "strum_ms":
        points = [(t, math.copysign(math.sqrt(abs(v)), v), *c) for t, v, *c in points]
        value = lambda v: v*abs(v)
    else:
        value = float

    sampled = [] if echo else _ControlSteps()
    sampled.append((points[0][0], value(points[0][1])))
    resolution = 128 if echo and key == "milliseconds" else 1000
    # Native discrete controls select the bin reached by the end of the frame.
    discrete = int(not echo and integral(key))
    for (start, a), (end, b) in pairwise(_segments(points)):
        if a != b and end > start:
            frames = (end-start)*frames_per_beat
            # Roundoff in cubic endpoints can put an exact stride just below an integer.
            stride = max(200, int(frames * travel / (resolution*abs(b-a)) + 1e-9))
            for offset in range(stride, math.ceil(frames), stride):
                fraction = min(1, (offset + discrete)/frames)
                sampled.append((start + offset/frames_per_beat, value(a + (b-a)*fraction)))
        sampled.append((end, value(b)))
    return sampled


def clocked(device, tempo, rate):
    if not (lanes := device.get("automation")):
        return device
    kind = device["type"]
    frames_per_beat = rate*60/tempo
    sampled = {key: _sample_lane(kind, key, points, frames_per_beat) for key, points in lanes.items()}
    return dict(device, automation=sampled, frames_per_beat=frames_per_beat)


def settings_at(device, beat):
    lanes = device.get("automation")
    if not lanes:
        return device
    kind = device["type"]
    settings = device.copy()
    # A native note lands on the first frame at or after its beat.
    # Max reads continuous parameters at the start of its 64-frame vector.
    clock = device["frames_per_beat"]
    frame = beat*clock
    if kind == "note_echo":
        sample_time = 64*math.floor(frame/64)/clock
    else:
        sample_time = max(beat, math.ceil(frame-1e-9)/clock)
    for key, points in lanes.items():
        switch = key in SWITCHES or key in MENUS
        time = beat if switch or isinstance(points, ModulationLane) else sample_time
        value = envelope_value(points, time, stepped=switch or isinstance(points, _ControlSteps),
                               log=logarithmic(kind, key))
        if key in MENUS:
            value = MENUS[key][int(value)]
        elif key in SWITCHES:
            value = bool(value)
        elif integral(key):
            value = math.floor(value + .5) if kind == "note_echo" or isinstance(points, ModulationLane) else int(value)
        settings[key] = value
    resolve_timing(settings)
    return settings


def resolve_timing(settings):
    """Use the same divisions and scale choices at import and during playback."""
    kind = settings["type"]
    if "rate_index" in settings:
        rates = ARP_RATES if kind == "arpeggiator" else NOTE_LENGTH_RATES
        settings["beats"] = rates[min(settings["rate_index"], len(rates)-1)]
    if "division" in settings:
        settings["sixteenths"] = settings["division"]
    if "retrigger" in settings:
        settings["retrigger_note"] = settings["retrigger"] == 1
        if settings["retrigger"] == 2:
            settings["retrigger_beats"] = RETRIGGER_BEATS[settings["reset_index"]]
        else:
            settings.pop("retrigger_beats", None)
    if "transpose_mode" in settings:
        mode = settings["transpose_mode"]
        if mode and not settings["use_current_scale"]:
            settings["transpose_scale"] = settings["transpose_key"], CLIP_SCALES[str(mode-1)]
        else:
            settings.pop("transpose_scale", None)
