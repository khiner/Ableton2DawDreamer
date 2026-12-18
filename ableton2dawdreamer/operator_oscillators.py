"""Translate the saved Operator oscillator settings to Faust voice controls."""

from functools import partial
import math

from .live_xml import flag, number, value
from .operator_envelopes import OPERATOR_SYNC_BEATS, SILENT_LEVEL, stage_controls, stage_levels, synced_seconds
from .operator_global import controls as global_controls, filter_tail_seconds, glide_schedule
from .runtime.operator_source import MAX_HARMONICS
from .runtime.parameters import DIVISORS


VOICE_COUNTS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32)


def operator_polyphony(device):
    index = int(value(device, "Globals/NumVoices"))
    if not 0 <= index < len(VOICE_COUNTS):
        raise ValueError(f"Operator/Globals/NumVoices = {index}")
    return {"voices": VOICE_COUNTS[index], "retrigger": bool(flag(device, "Globals/RetriggerMode"))}


# Saved algorithm order in the Live 12 selector. Edges use source then target.
ALGORITHMS = (
    ("DC CB BA", "A"),
    ("CB DB BA", "A"),
    ("CB BA DA", "A"),
    ("DB DC BA CA", "A"),
    ("DC CB CA", "AB"),
    ("DC CB", "AB"),
    ("BA CA DA", "A"),
    ("BA DC", "AC"),
    ("DA DB DC", "ABC"),
    ("DC", "ABC"),
    ("", "ABCD"),
)


def routing_controls(algorithm):
    edges, carriers = ALGORITHMS[algorithm]
    settings = {
        f"opEdge{ord(source)-ord('A')}-{ord(target)-ord('A')}": 1
        for source, target in edges.split()
    }
    settings.update({f"opCarrier{ord(letter)-ord('A')}": 1 for letter in carriers})
    return settings


HARMONIC_COUNTS = (3, 4, 6, 8, 16, 32, 64)
REPEAT_ROLLOFF = (0, .25, .5, 1, 3, 4)
WAVEFORM_KINDS = {1: 2, 2: 3, 10: 4, 18: 5, 20: 6, 21: 7}


def user_partials(harmonic):
    repeat = int(number(harmonic, "ExpansionMode", 0, len(REPEAT_ROLLOFF)-1))
    size = (16, 32, 64)[int(number(harmonic, "NumHarmonics", 0, 2))]
    partials = {}
    for harmonic_number in range(1, size+1):
        level = number(harmonic, f"Harmonics.{harmonic_number-1}", 0, 1)
        if level:
            partials[harmonic_number] = 10 ** (48 * (level-1) / 20)
    if repeat:
        rolloff = REPEAT_ROLLOFF[repeat]
        partials = {
            harmonic_number: magnitude / (1+rolloff*(harmonic_number-1))
            for start, magnitude in partials.items()
            for harmonic_number in range(start, MAX_HARMONICS+1, size)
        }
    if partials and value(harmonic, "Normalize") == "true":
        peak = max(abs(sum(amplitude*math.sin(2*math.pi*harmonic_number*i/4096)
                           for harmonic_number, amplitude in partials.items()))
                   for i in range(4096))
        partials = {harmonic_number: amplitude/peak
                    for harmonic_number, amplitude in partials.items()}
    return partials


def waveform_controls(osc, index):
    code = int(number(osc, "WaveForm", 0, 22))
    if code == 0:
        return {}
    if code in WAVEFORM_KINDS:
        return {f"opWave{index}": WAVEFORM_KINDS[code]}
    if 3 <= code <= 9 or 11 <= code <= 17:
        odd = code >= 11
        count = HARMONIC_COUNTS[code-(11 if odd else 3)]
        partials = {n: (4 if odd else 2) / (math.pi * n)
                    for n in range(1, (2*count if odd else count+1), 2 if odd else 1)}
    elif code == 19:
        partials = {n: 8 * (-1)**(n//2) / (math.pi*n)**2 for n in range(1, 16, 2)}
    else:
        partials = user_partials(osc.find("UserHarmonics"))
    return {f"opWave{index}": 1,
            **{f"opPartial{index}-{n}": amplitude for n, amplitude in partials.items()}}


def oscillator_controls(osc, index, tempo, automation=()):
    read = partial(number, osc)
    if value(osc, "IsOn") == "false":
        return {}
    level = read("Volume", 0, 1)
    if level <= SILENT_LEVEL and f"opLevel{index}" not in automation:
        return {}
    velocity_tuning = read("Tune/VelCoarseScale", -100, 100)
    coarse = read("Tune/Coarse", 0, 48)
    fine = read("Tune/Fine", 0, 1000)
    fixed = 0
    fixed_mode = value(osc, "Tune/FixedFrequencyOn") == "true"
    if fixed_mode:
        multiplier = int(read("Tune/FixedFrequencyMulti", 0, 5))
        if multiplier:
            fixed = read("Tune/FixedFrequency", 10, 2000) * 10**(multiplier-4)
    mode = int(read("Envelope/LoopMode", 0, 4))
    repeat = 0.125
    if mode in (2, 3):
        division = int(read("Envelope/RepeatTime", 0, len(OPERATOR_SYNC_BEATS)-1))
        repeat = synced_seconds(division, tempo)
    settings = {
        "On": 1,
        "LoopMode": mode,
        "LoopTime": read("Envelope/LoopTime", 0, 60000) / 1000 if mode == 1 else 0,
        "Repeat": repeat,
        "SyncGrid": 15 / tempo,
        "Fixed": fixed,
        "FixedMode": int(fixed_mode),
        "Level": level,
        "KeyScale": read("KeyScale", -100, 100) / 100,
        "VelocityTime": read("Envelope/TimeVelScale", -100, 100) / 100,
        "VelocityTuning": velocity_tuning / 100,
        "VelocityQuantized": int(value(osc, "Tune/VelCoarseScaleQuantized") == "true"
                                 and velocity_tuning != 0),
        "Velocity": read("VelScale", -100, 100) / 100,
        "Ratio": (coarse or 0.5) * (1 + fine / 1000),
        "Phase": read("Phase", 0, 100) / 100,
        "Retrigger": int(value(osc, "Retrigger") == "true"),
        "Feedback": read("Feedback", 0, 100) / 100,
    }
    levels = stage_levels(read, "Envelope/", 0, 1)
    for label, (_, level) in zip(("Initial", "Peak", "Sustain", "End"), levels):
        settings[label] = level if level > SILENT_LEVEL else 0
    settings.update(stage_controls(read, "Envelope/", shape=(("Slope", "Curve"),)))
    controls = {f"op{label}{index}": setting for label, setting in settings.items()}
    if not fixed_mode and (f"opCoarse{index}" in automation or f"opFine{index}" in automation):
        controls.update({f"opCoarse{index}": coarse, f"opFine{index}": fine})
    controls.update(waveform_controls(osc, index))
    return controls


def parse_operator_fm(device, tempo=120, automation=(), *, links=None):
    settings = global_controls(device, tempo, automation)
    settings["opVolume"] = number(device, "Globals/Volume", 0, 64)
    for index in range(4):
        osc = device.find(f"Operator.{index}")
        if osc is None:
            raise ValueError(f"missing Operator/Operator.{index}")
        settings.update(oscillator_controls(osc, index, tempo, automation))
    algorithm = int(number(device, "Globals/Algorithm", 0, len(ALGORITHMS)-1))
    settings.update(routing_controls(algorithm))
    # Bound release over the supported MIDI note and velocity range.
    key_scale = settings["opEnvKeyTime"]
    time_scale = 2 ** (3 * (settings["opEnvTime"] + max(70 * key_scale, -57 * key_scale) / 64))
    tails = []
    for index in range(4):
        if not settings.get(f"opOn{index}"):
            continue
        seconds = settings[f"opRelease{index}"]
        if settings[f"opLoopMode{index}"] == 4:
            seconds += settings[f"opAttack{index}"] + settings[f"opDecay{index}"]
        velocity_time = settings[f"opVelocityTime{index}"]
        tails.append(seconds * 2 ** max(0, 8*.55*velocity_time, -8*.45*velocity_time))
    # A later variation or controller take can reach either mapped filter endpoint.
    bounds = settings.copy()
    for key, points in dict(automation).items():
        if key in settings:
            divisor = DIVISORS["Operator"].get(key, 1)
            limits = (links or {}).get(key, {}).get("range", ())
            values = [settings[key], *(p[1] for p in points), *(v/divisor for v in limits)]
            bounds[key] = (min if key == "opCutoff" else max)(values, key=abs)
    polyphony = operator_polyphony(device)
    return dict(
        kind="operator_fm",
        **polyphony,
        controls=settings,
        release_seconds=max(tails, default=0) * time_scale,
        filter_tail_seconds=filter_tail_seconds(bounds),
        **glide_schedule(device, polyphony["voices"]),
    )
