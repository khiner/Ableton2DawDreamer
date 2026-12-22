"""Live 12 tonal effect profiles. Device bypass is handled by the caller."""

from functools import partial

from .live_xml import (Parameter, SYNC_BEATS, automation_targets, read_controls, detector_eq, detector_input, exact_choice, flag, integer, number, sidechain_source)


def _enum(dev, path, count):
    return int(exact_choice(dev, path, *map(str, range(count))))


def _off(dev, *paths):
    for path in paths:
        exact_choice(dev, path, "false")


def utility(dev, tempo):
    _off(dev, "LegacyMode")
    mode = _enum(dev, "ChannelMode", 4)
    read = partial(number, dev)
    settings = {}
    if mode != 1:
        settings["input_mode"] = mode
    if flag(dev, "MidSideBalanceOn"):
        settings.update(ms_mode=1, ms_balance=max(0, read("MidSideBalance", -1, 2)))
    if flag(dev, "BassMono"):
        settings.update(bass_mono=1, bass_hz=read("BassMonoFrequency", 50, 500))
    if flag(dev, "DcFilter"):
        settings["dc_filter"] = 1
    settings.update(
        level=read("Gain", 0, 64), balance=read("Balance", -1, 1),
        width=read("StereoWidth", 0, 4), mono=flag(dev, "Mono"),
        invert_l=flag(dev, "PhaseInvertL"), invert_r=flag(dev, "PhaseInvertR"),
        mute=flag(dev, "Mute"),
    )
    return dict(kind="utility", controls=settings)


def eq8_bands(dev):
    for bank in "AB" if _enum(dev, "Mode", 3) else "A":
        for index in range(8):
            path = f"Bands.{index}/Parameter{bank}/"
            prefix = "" if bank == "A" else "b"
            yield path, {key: f"{prefix}{key}{index+1}" for key in ("on", "mode", "hz", "q", "db")}


def eq8_fields(dev):
    fields = {"GlobalGain": "output_db", "Scale": "scale"}
    for path, keys in eq8_bands(dev):
        fields.update({path+"IsOn": (keys["on"], "BoolEvent"), path+"Mode": (keys["mode"], "EnumEvent"),
                       path+"Freq": keys["hz"], path+"Q": keys["q"], path+"Gain": keys["db"]})
    return fields


def eq8(dev, tempo, *, automation=()):
    channels = _enum(dev, "Mode", 3)
    oversampled = _enum(dev, "Precision", 2)
    scale = number(dev, "Scale", -2, 2)
    _off(dev, "AuditionOnOff", "Live8ShelfScaleLegacyMode")
    settings = dict(output_db=number(dev, "GlobalGain", -24, 24))
    if scale != 1:
        settings["scale"] = scale
    if channels:
        settings["channels"] = channels
    for path, keys in eq8_bands(dev):
        on = flag(dev, path + "IsOn")
        if keys["on"] in automation:
            settings[keys["on"]] = on
        elif not on:
            continue
        mode = _enum(dev, path + "Mode", 8)
        settings[keys["mode"]] = mode or 8
        settings[keys["hz"]] = number(dev, path + "Freq", 10, 22000)
        settings[keys["q"]] = number(dev, path + "Q", 0.1, 18)
        if mode in (2, 3, 5) or keys["mode"] in automation:
            settings[keys["db"]] = number(dev, path + "Gain", -15, 15)
            if (mode == 3 or keys["mode"] in automation) and flag(dev, "AdaptiveQ"):
                settings["adaptive_q"] = 1
    return dict(kind="eq8_os" if oversampled else "eq8", controls=settings)


FILTER = dict(
    hz=Parameter("Filter_Frequency", number, 19.99, 20000), resonance=Parameter("Filter_Resonance", number, 0, 1),
    drive=Parameter("Filter_Drive", number, 0, 1), morph=Parameter("Filter_Morph", number, 0, 1),
    dj=Parameter("Filter_DjControl", number, -1, 1), vowel=Parameter("Filter_VowelFormant", number, -1, 1),
    vowel_pitch=Parameter("Filter_VowelPitch", number, -36, 36), mix=Parameter("DryWet", number, 0, 1),
    output=Parameter("Output", number, 0, 1), clip=Parameter("SoftClipOn", flag),
    lfo=Parameter("Lfo_Amount", number, 0, 1), env=Parameter("Envelope_Amount", number, -1, 1),
)
FOLLOWER = dict(attack=Parameter("Envelope_Attack", number, 0, 10),
                release=Parameter("Envelope_Release", number, 0, 10), hold=Parameter("Envelope_HoldOn", flag))


def auto_filter(dev, tempo, *, automation=()):
    shape = _enum(dev, "Filter_Type", 10)
    read = partial(number, dev)
    settings = read_controls(dev, FILTER)
    settings.update(highpass=int(shape == 1), shape=shape, slope=_enum(dev, "Filter_Slope", 2),
                    circuit=_enum(dev, "Filter_Circuit", 4))
    if shape == 4:
        settings["morph_slope"] = _enum(dev, "Filter_MorphSlope", 4)
    if settings["lfo"] or "lfo" in automation:
        mode = int(exact_choice(dev, "Lfo_TimeMode", "0", "2", "5"))
        if mode == 0:
            hz = read("Lfo_Frequency", 0.01, 60.001)
        elif mode == 5:
            hz = 4 * tempo / (60 * read("Lfo_Sixteenth", 1, 64))
        else:
            divisions = SYNC_BEATS[:16]
            index = _enum(dev, "Lfo_SyncedRate", len(divisions))
            hz = tempo / (60 * divisions[index])
        settings.update(
            rate=hz, synced=int(mode != 0), wave=_enum(dev, "Lfo_Waveform", 8),
            phase=read("Lfo_Phase", 0, 360), offset=read("Lfo_PhaseOffset", -360, 360),
            spin=read("Lfo_Spin", -1, 1) if _enum(dev, "Lfo_StereoMode", 2) else 0,
        )
        read("Lfo_Smoothing", 0, 0)
        read("Lfo_Morph", 0, 0)
        exact_choice(dev, "Lfo_QuantizationMode", "0")
    external = flag(dev, "SideChain/OnOff")
    if settings["env"] or "env" in automation or "detector_eq" in automation or external:
        settings.update(read_controls(dev, FOLLOWER))
        if (settings["env"] or "env" in automation) and flag(dev, "Envelope_SahOn"):
            division = read("Envelope_SahRate", -6, 2)
            settings["env_hold_hz"] = tempo / (240 * 2 ** min(division, 0))
        if flag(dev, "SideChainEq_On") or "detector_eq" in automation:
            # The upper saved mode values resolve to the high-pass response.
            mode = min(5, _enum(dev, "SideChainEq_Mode", 8))
            settings.update(detector_eq(dev, "SideChainEq_", mode))
            settings["detector_eq"] = flag(dev, "SideChainEq_On")
    if external:
        source = sidechain_source(dev)
        settings.update(detector_input(dev))
        settings["listen"] = flag(dev, "SideChainListen")
        return dict(kind="auto_filter_sidechain", controls=settings, sidechain=source)
    return dict(kind="auto_filter", controls=settings)


CHANNEL_EQ = dict(
    low=Parameter("LowShelfGain", number, .17, 5.7), mid=Parameter("MidGain", number, .24, 4.01),
    high=Parameter("HighShelfGain", number, .17, 5.7), hz=Parameter("MidFrequency", number, 119.99, 7500.01),
    level=Parameter("Gain", number, .24, 4.01), highpass=Parameter("HighpassOn", flag),
)
SATURATOR = dict(
    curve=Parameter("Type", integer, 7), drive_db=Parameter("PreDrive", number, -36, 36),
    output_db=Parameter("PostDrive", number, -36, 0), mix=Parameter("DryWet", number, 0, 1),
    post=Parameter("PostClip", integer, 2), dc=Parameter("PreDcFilter", flag),
)
COLOR = dict(base_db=Parameter("BaseDrive", number, -36, 36), color_hz=Parameter("ColorFrequency", number, 29.99999, 18500),
             width=Parameter("ColorWidth", number, 0, 1), depth_db=Parameter("ColorDepth", number, -24, 24))
SHAPER = {"ws_" + name.lower(): Parameter("Ws" + name, number, 0, 1)
          for name in ("Drive", "Lin", "Curve", "Damp", "Period", "Depth")}
BASS = dict(threshold_db=Parameter("BassShaperThreshold", number, -50, 0))
REDUX = dict(
    bits=Parameter("BitDepth", integer, 16, low=1), hz=Parameter("SampleRate", number, 20, 40000),
    mix=Parameter("DryWet", number, 0, 1), jitter=Parameter("Jitter", number, 0, 1),
    shape=Parameter("QuantizerShape", number, 0, 1), shift=Parameter("QuantizerDcShift", flag),
    pre=Parameter("EnablePreFilter", flag), post=Parameter("EnablePostFilter", flag),
    post_offset=Parameter("PostFilterValue", number, -5, 5),
)
OVERDRIVE = dict(
    center_hz=Parameter("MidFreq", number, 50, 20000), octaves=Parameter("BandWidth", number, .5, 9),
    dynamics=Parameter("PreserveDynamics", number, 0, 1), drive=Parameter("Drive", number, 0, 100),
    tone=Parameter("Tone", number, 0, 100), mix=Parameter("DryWet", number, 0, 100),
)


def channel_eq(dev, tempo):
    return dict(kind="channel_eq", controls=read_controls(dev, CHANNEL_EQ))


def saturator(dev, tempo, *, automation=()):
    settings = read_controls(dev, SATURATOR)
    settings["hq"] = flag(dev, "Oversampling")
    color = flag(dev, "ColorOn")
    if color or "color" in automation:
        settings.update(read_controls(dev, COLOR))
    if "color" in automation or COLOR.keys() & set(automation):
        settings["color"] = color
    for mode, knobs in ((2, BASS), (7, SHAPER)):
        if settings["curve"] == mode or "curve" in automation:
            settings.update(read_controls(dev, knobs))
    return dict(kind="saturator", controls=settings)


def redux(dev, tempo):
    settings = read_controls(dev, REDUX)
    settings["eco"] = flag(dev, "EcoProcessing")
    return dict(kind="redux", controls=settings)


def overdrive(dev, tempo):
    return dict(kind="overdrive", controls=read_controls(dev, OVERDRIVE))
