"""Live knob travel, shared by macro mapping and Arrangement interpolation."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
import math

DYNAMICS = {"compressor", "compressor_sidechain", "gate", "gate_sidechain"}
DELAY_SIXTEENTHS = (1, 2, 3, 4, 5, 6, 8, 16)


class ModulationLane(list):
    """Control samples already interpolated on the modulator clock."""


# Devices that lack an internal On switch can still crossfade to their dry input.
EXTERNAL_BYPASS = {
    "utility", "auto_filter", "auto_filter_sidechain", "eq8", "eq8_os", "eq_three", "channel_eq", "redux",
    "chorus_ensemble", "delay", "filter_delay", "filter_delay_multi", "reverb", "auto_pan", "flanger",
    *DYNAMICS, "limiter", "shifter", "shifter_midi",
    "overdrive", "saturator", "corpus",
}


LEVEL_STAGES = ("Attack", "Decay", "Sustain", "Release")


def _operator_knobs():
    fields = {
        "Globals/Volume": "opVolume", "Globals/Panorama": "opPan", "Globals/Tone": "opTone",
        "Globals/SpreadAmount": "opSpread",
        "Globals/Transpose": "opTranspose", "Globals/PanoramaKeyScale": "opPanKey",
        "Globals/PanoramaRndScale": "opPanRandom", "EnvScale/EnvTime": "opEnvTime",
        "EnvScale/EnvTimeKeyScale": "opEnvKeyTime", "Filter/Frequency": "opCutoff",
        "Filter/Resonance": "opResonance", "Filter/FrequencyVelScale": "opCutoffVelocity",
        "Filter/FrequencyKeyScale": "opCutoffKey", "Filter/Drive": "opFilterDrive",
        "Filter/Morph": "opFilterMorph", "Filter/EnvelopeAmount": "opFilterEnv",
        "Shaper/Drive": "opShaperDrive", "Shaper/DryWet": "opShaperMix",
        "Lfo/LfoAmount": "opLfoDepth", "Lfo/LfoAmountA": "opLfoPrimary",
        "Lfo/LfoRateKeyScale": "opLfoKey", "Lfo/LfoAmountVelScale": "opLfoVelocity",
    }

    def envelope(path, index, oscillator=False):
        prefix = "op" if oscillator else "opEnv"
        fields[path+"TimeVelScale"] = f"{prefix}VelocityTime{index}"
        for stage, label in zip(LEVEL_STAGES, ("Initial", "Peak", "Sustain", "End")):
            base = prefix + stage
            fields[path+stage+"Level"] = (prefix+label if oscillator else base+"Level") + str(index)
            if stage != "Sustain":
                fields[path+stage+"Time"] = base + str(index)
                fields[path+stage+"Slope"] = base + ("Curve" if oscillator else "Slope") + str(index)

    for i, path in enumerate(("PitchEnv/PitchEnv/", "Filter/Envelope/", "Lfo/LfoEnv/")):
        envelope(path, i)
    for i in range(4):
        path = f"Operator.{i}/"
        envelope(path+"Envelope/", i, oscillator=True)
        for field, label in (("Volume", "Level"), ("Feedback", "Feedback"), ("Tune/Coarse", "Coarse"),
                             ("Tune/Fine", "Fine"), ("Tune/VelCoarseScale", "VelocityTuning"),
                             ("KeyScale", "KeyScale"), ("VelScale", "Velocity"), ("Phase", "Phase")):
            fields[path+field] = f"op{label}{i}"
    return fields


OPERATOR_KNOBS = _operator_knobs()


TENSION_KNOBS = {name: name[0].lower() + name[1:] for name in """
    VibratoSpeed VibratoFadeIn VibratoAmount VibratoError VibratoDelay
    GeoExcitatorPosition GeoDamperPosition ExcitatorParameterX ExcitatorStiffness
    ExcitatorVelocity ExcitatorDamping PickupPosition DamperMass DamperStiffness
    DamperVelocity DamperDamping StringDamping StringDecay StringDecayRatio
    StringInharmonicity TerminationFingerStiffness TerminationFingerForce
    TerminationFretStiffness FilterCutoffFrequency FilterQFactor
    FilterEnvelopeAttack FilterEnvelopeDecay FilterEnvelopeSustain FilterEnvelopeRelease
    BodyDecay BodyLowCut BodyHighCut BodyLevel BodyMix
""".split()}
TENSION_KNOBS.update(LFODelay="lfoDelay", LFOFadeIn="lfoFade", FilterEnvelopeAttackMod="envAttackMod",
                     FilterEnvelopeAmpMod="envAmpMod", VibratoModWheel="ModWheelTarget")


# Saved units differ from the renderer on these controls. Apply the same
# conversion to manual values, envelopes and rack destinations.
DIVISORS = {
    "MidiArpeggiator": dict(gate=100),
    "MidiNoteLength": dict(gate=100, balance=100),
    "MidiChord": dict(tension=100, crescendo=100),
    "MxDeviceMidiEffect": dict(delay_gain=100, feedback=100, sync_offset=100),
    "Reverb": dict(predelay=1000, decay=1000, stereo_width=100,
                   early_gain=1.12201846, diffuse_gain=1.25892544),
    "MultiSampler": {"amount": 100, **{f"{env}.{key}": 1000
                        for env in ("amp", "pitch_env", "filter_env") for key in ("attack", "decay", "release")}},
    "OriginalSimpler": {key: 1000 for key in ("attack", "decay", "release", "fadeIn", "fadeOut",
                                             "filterAttack", "filterDecay", "filterRelease", "lfoAttack")},
    "Operator": {
        **{key: 100 for key in ("opSpread", "opEnvTime", "opEnvKeyTime", "opPanKey", "opPanRandom", "opLfoPrimary",
                                "opFilterEnv", "opCutoffVelocity", "opCutoffKey", "opShaperMix")},
        **{f"op{key}{i}": 100 for i in range(4)
           for key in ("Feedback", "Velocity", "KeyScale", "VelocityTime", "VelocityTuning", "Phase")},
        **{f"opEnvVelocityTime{i}": 100 for i in range(3)},
        **{f"op{prefix}{key}{i}": 1000 for prefix, count in (("", 4), ("Env", 3))
           for key in ("Attack", "Decay", "Release") for i in range(count)},
    },
    "Overdrive": dict(drive=100, tone=100, mix=100),
}


def knob(x):
    """Map Live's midpoint detent to the continuous control scale."""
    return min(128*x, 1+126*x)/127


# Analog stores knob travel. The voice consumes seconds, Hz and linear gains.
ANALOG_SCALES = {
    "level": (lambda x: knob(x)**2, 1),
    "oscillator": (lambda x: .01*300**knob(x), 3),
    "amplifier": (lambda x: .01*200**knob(x), 2),
    "noiseColor": (lambda x: 20*1000**x, 20000),
    "vibrato": (lambda x: .0024*(2/.0024)**knob(x) if x else 0, 2),
    "vibratoHz": (lambda x: .25+9.75*knob(x), 10),
    "pitchTime": (lambda x: .01*1024**knob(x), 10.24),
    "lfoHz": (lambda x: .05*334**knob(x), 16.7),
    **dict.fromkeys(("cutoff", "resonance", "sustain"), (knob, 1)),
    **dict.fromkeys(("attack", "decay", "release", "glide"), (lambda x: .005*3000**knob(x), 15)),
    **dict.fromkeys(("lfoDelay", "lfoFade", "vibratoDelay", "vibratoFade"), (lambda x: 5*x**2, 5)),
}
ANALOG_SCALES["noiseLevel"] = ANALOG_SCALES["oscillator"]


def patch_bounds(kind, name):
    if name == "midiBend":
        return -1, 1
    if kind == "analog":
        if name in ANALOG_SCALES:
            return 0, ANALOG_SCALES[name][1]
        return (-1 if name[0].isupper() else 0), 1
    if name in ("phase", "offset"):
        return -360, 360
    if name == "center":
        return 20, 20000
    if name == "bandwidth":
        return 0, 12
    if "KeyTo" in name or "VelTo" in name or name == "noiseSweep":
        return -5, 5
    magnitude = {"fine": 100, "transpose": 48, "tuning": 2}.get(name)
    if magnitude:
        return -magnitude, magnitude
    signed = name in {"detune", "spin", "pan", "material", "brightness", "stretch", "pitchEnv"}
    return (-1 if signed or name.endswith("Mod") else 0), 1


def division_ms(tempo, division):
    if not 0 <= division < len(DELAY_SIXTEENTHS) or division != int(division):
        raise ValueError(f"invalid Filter Delay division {division}")
    return 15000 / tempo * DELAY_SIXTEENTHS[int(division)]


# The importer addresses XML tags and the renderer addresses DSP names.
LOG_CONTROLS = {
    name: keys
    for tag, kind, keys in (
        ("ChannelEq", "channel_eq", {"hz", "low", "mid", "high", "level"}),
        ("AutoFilter2", "auto_filter", {"hz", "rate", "attack", "release", "detector_hz", "detector_q"}),
        ("Eq8", "eq8", {f"{bank}{key}{i}" for i in range(1, 9)
                        for bank in ("", "b") for key in ("hz", "q")}),
        ("FilterEQ3", "eq_three", {"low_hz", "high_hz"}),
        ("Compressor2", "compressor", {"attack", "release", "detector_hz", "detector_q"}),
        ("Gate", "gate", {"attack", "release", "hold", "detector_hz", "detector_q"}),
        ("Reverb", "reverb", {"predelay", "decay", "room_size", "filter_hz", "bass_hz", "treble_hz",
                              "spin_hz", "mod_hz"}),
        ("Saturator", "saturator", {"color_hz"}),
        ("MidiNoteLength", "note_length", {"milliseconds", "decay_ms"}),
        ("MidiArpeggiator", "arpeggiator", {"milliseconds", "velocity_decay_ms"}),
        ("Overdrive", "overdrive", {"center_hz"}),
        ("Limiter", "limiter", {"release_ms"}),
        ("Chorus2", "chorus_ensemble", {"rate"}),
        ("AutoPan2", "auto_pan", {"rate"}),
        ("PhaserNew", "flanger", {"rate", "rate2", "cutoff", "safe_bass", "env_attack", "env_release"}),
        ("Delay", "delay", {"filter_hz", "modulation_rate"}),
        ("Shifter", "shifter", {"lfo_rate", "attack", "release", "feedback_tone", "window"}),
        ("Resonator", "resonators", {"filter_hz"}),
        ("DrumBuss", "drum_buss", {"boom_hz", "damp_hz", "gain"}),
        ("Echo", "echo", {"seconds0", "seconds1", "highpass_hz", "lowpass_hz", "rate_hz",
                          "smoothing", "gate_release", "duck_release"}),
        ("GrainDelay", "grain_delay", {"frequency_hz"}),
        ("MultibandDynamics", "multiband", {"low_hz", "high_hz", "time_scale",
                                           "attack0", "attack1", "attack2", "release0", "release1", "release2"}),
        ("Erosion2", "erosion", {"frequency_hz"}),
        ("Tube", "dynamic_tube", {"attack_ms", "release_ms"}),
        ("Operator", "operator_fm", {"opCutoff"} | {
            key for key, divisor in DIVISORS["Operator"].items() if divisor == 1000}),
        ("Drift", "drift", {"cutoff", "highpass", "lfoRate", "decay",
                            "modAttack", "modDecay", "modRelease"}),
        ("OriginalSimpler", "simpler", {"filterHz", "lfoRate", *DIVISORS["OriginalSimpler"]}),
        ("DrumCell", "drum_sampler", {"filterHz", "attack", "hold", "decay"}),
        ("MultiSampler", "sampler", {"cutoff"}),
        ("Corpus", "corpus", {"center"}),
        ("UltraAnalog", "analog", {"noiseColor", "noiseLevel"} | {
            f"{name}{i}" for name in ("release", "attack", "decay", "oscillator", "amplifier", "pitchTime", "lfoHz")
            for i in range(1, 5)}),
        ("FilterDelay", "filter_delay", {"level", "dry", "hz"}),
    )
    for name in (tag, kind)
}


def logarithmic(kind, key):
    kind = kind.removesuffix("_os").removesuffix("_midi")
    if kind == "multiband_sc":
        kind = "multiband"
    if kind in ("FilterDelay", "filter_delay"):
        key = key.partition("_")[0]
    return key in LOG_CONTROLS.get(kind, ())


def in_range(value, bounds):
    """Reversed macro thresholds select the outside of the inclusive range."""
    low, high = sorted(bounds)
    return ((value >= low) & (value <= high)) ^ (bounds[0] > bounds[1])


def _inverse(function, target, high=1., iterations=36):
    low = 0.
    for _ in range(iterations):
        mid = (low + high)/2
        if function(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high)/2


def cubic(t, a, b):
    return 3*(1-t)*t*((1-t)*a + t*b) + t**3


def bezier_fraction(x, handles):
    x1, y1, x2, y2 = handles
    t = _inverse(lambda t: cubic(t, x1, x2), x)
    return cubic(t, y1, y2)


def envelope_value(points, beat, *, left_limit=False, stepped=False, log=False):
    """At a jump, read the outgoing value at clip end and the incoming value at onset."""
    search = bisect_left if left_limit else bisect_right
    i = search(points, beat, key=lambda point: point[0])
    if stepped or not i or i == len(points):
        return points[max(0, i-1)][1]
    start, a, *curve = points[i-1]
    end, b = points[i][:2]
    fraction = (beat - start) / (end - start)
    if curve:
        fraction = bezier_fraction(fraction, curve[0])
    if log and a > 0 and b > 0:
        return a * (b/a)**fraction
    return a + fraction*(b-a)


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


def envelope_segments(points):
    # Live restarts its linear control clock on each of 16 equal
    # subdivisions of the Bezier parameter (not of elapsed time).
    yield points[0][:2]
    for (start, a, *curve), (end, b, *_) in pairwise(points):
        if curve and end > start and a != b:
            x1, y1, x2, y2 = curve[0]
            for i in range(1, 16):
                yield [start + (end-start)*cubic(i/16, x1, x2), a + (b-a)*cubic(i/16, y1, y2)]
        yield [end, b]


def clip_points(bounds, loop, points):
    """Draw local events in Arrangement beats, keeping both sides of each wrap."""
    events = list(envelope_segments(points))
    for cursor, position, length in clip_segments(bounds, loop):
        end = position + length
        yield [cursor, envelope_value(events, position)]
        for beat, v in events:
            if position < beat < end:
                yield [cursor + (beat - position), v]
        yield [cursor + length, envelope_value(events, end, left_limit=True)]


def mixer_db(travel):
    return 34*(travel-1) - 144*max(0, .477-travel)**2 - 3.2*max(0, 1-travel/.045)**2


def fader_scale(db, high=1., iterations=36):
    """Pair a fader's gain-to-travel mapping with its playback gain."""
    def travel(gain):
        return 0. if gain <= .000316228 else _inverse(db, 20*math.log10(gain), high, iterations)

    return travel, lambda x: 10**(db(x)/20)


# Utility is linear in dB above -17.5 dB. The power curve below the knee
# reaches silence with a continuous slope at the join.
UTILITY_KNEE = 10**(-17.5/20)
UTILITY_POWER = 35*math.log(10)/40


def utility_travel(gain):
    if gain < 0:
        raise ValueError("negative Utility gain")
    if gain < UTILITY_KNEE:
        return .5*(gain/UTILITY_KNEE)**(1/UTILITY_POWER)
    return 1 + 20*math.log10(gain)/35


def utility_gain(x):
    return UTILITY_KNEE*(2*x)**UTILITY_POWER if x < .5 else 10**(35*(x-1)/20)


DRIFT_MIN_RELEASE = .01

# Drift oscillator gain has a linear foot below 10% and quadratic travel above it.
DRIFT_KNEE = .008
DRIFT_MAX = 10**(6/20)


def drift_travel(gain):
    if gain < DRIFT_KNEE:
        return .1*gain/DRIFT_KNEE
    return .1 + .9*math.sqrt((gain-DRIFT_KNEE)/(DRIFT_MAX-DRIFT_KNEE))


def drift_gain(travel):
    if travel < .1:
        return DRIFT_KNEE*travel/.1
    return DRIFT_KNEE + (DRIFT_MAX-DRIFT_KNEE)*((travel-.1)/.9)**2


def _power(low, high, exponent):
    span = high - low
    return (lambda value: (max(0., value-low)/span)**exponent,
            lambda position: low + span*position**(1/exponent))


# These controls update in increments of normalized knob travel.
SAMPLED_KNOBS = {
    ("redux", "hz"): _power(20, 40000, .3),
    ("drift", "attack"): _power(0, 60, .2),
    ("drift", "release"): _power(DRIFT_MIN_RELEASE, 60, .2),
}

_XML_TAG = {"redux": "Redux2", "drift": "Drift"}
FADER = fader_scale(mixer_db, high=2., iterations=32)
MAPPED_KNOBS = {
    ("MixerDevice", "level"): FADER,
    ("Compressor2", "threshold"): FADER,
    ("Gate", "threshold"): FADER,
    ("StereoGain", "level"): (utility_travel, utility_gain),
    ("StereoGain", "width"): (math.sqrt, lambda x: x**2),
    **{(_XML_TAG[kind], key): scale for (kind, key), scale in SAMPLED_KNOBS.items()},
}
