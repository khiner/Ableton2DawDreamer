"""Static Live 12 tonal effect profiles. Device bypass is handled by the caller."""

from functools import partial

from live_xml import (SYNC_BEATS, detector_eq, detector_input, exact_choice,
                      flag, integer, number, sidechain_source)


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


def eq8(dev, tempo):
    channels = _enum(dev, "Mode", 3)
    oversampled = _enum(dev, "Precision", 2)
    scale = number(dev, "Scale", -2, 2)
    _off(dev, "AuditionOnOff", "Live8ShelfScaleLegacyMode")
    settings = dict(output_db=number(dev, "GlobalGain", -24, 24))
    if scale != 1:
        settings["scale"] = scale
    if channels:
        settings["channels"] = channels
    for side in "AB" if channels else "A":
        prefix_key = "" if side == "A" else "b"
        for i in range(8):
            prefix = f"Bands.{i}/Parameter{side}/"
            if not flag(dev, prefix + "IsOn"):
                continue
            mode = _enum(dev, prefix + "Mode", 8)
            band = str(i + 1)
            settings[prefix_key + "mode" + band] = 8 if mode == 0 else mode
            settings[prefix_key + "hz" + band] = number(dev, prefix + "Freq", 10, 22000)
            settings[prefix_key + "q" + band] = number(dev, prefix + "Q", 0.1, 18)
            if mode in (2, 3, 5):
                gain = number(dev, prefix + "Gain", -15, 15)
                settings[prefix_key + "db" + band] = gain
                if gain:
                    _off(dev, "AdaptiveQ")
    return dict(kind="eq8_os" if oversampled else "eq8", controls=settings)


def auto_filter(dev, tempo):
    shape = _enum(dev, "Filter_Type", 10)
    read = partial(number, dev)
    settings = dict(
        hz=read("Filter_Frequency", 19.99, 20000), resonance=read("Filter_Resonance", 0, 1),
        highpass=int(shape == 1), shape=shape, slope=_enum(dev, "Filter_Slope", 2),
        circuit=_enum(dev, "Filter_Circuit", 4), drive=read("Filter_Drive", 0, 1),
        morph=read("Filter_Morph", 0, 1), dj=read("Filter_DjControl", -1, 1),
        vowel=read("Filter_VowelFormant", -1, 1), vowel_pitch=read("Filter_VowelPitch", -36, 36),
        mix=read("DryWet", 0, 1), output=read("Output", 0, 1), clip=flag(dev, "SoftClipOn"),
        lfo=read("Lfo_Amount", 0, 1), env=read("Envelope_Amount", -1, 1),
    )
    if shape == 4:
        settings["morph_slope"] = _enum(dev, "Filter_MorphSlope", 4)
    if settings["lfo"]:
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
    if settings["env"] or external:
        settings.update(attack=read("Envelope_Attack", 0, 10), release=read("Envelope_Release", 0, 10),
                        hold=flag(dev, "Envelope_HoldOn"))
        if settings["env"] and flag(dev, "Envelope_SahOn"):
            division = read("Envelope_SahRate", -6, 2)
            settings["env_hold_hz"] = tempo / (240 * 2 ** min(division, 0))
        if flag(dev, "SideChainEq_On"):
            # The upper saved mode values resolve to the high-pass response.
            mode = min(5, _enum(dev, "SideChainEq_Mode", 8))
            settings.update(detector_eq(dev, "SideChainEq_", mode))
    if external:
        source = sidechain_source(dev)
        settings.update(detector_input(dev))
        settings["listen"] = flag(dev, "SideChainListen")
        return dict(kind="auto_filter_sidechain", controls=settings, sidechain=source)
    return dict(kind="auto_filter", controls=settings)


def channel_eq(dev, tempo):
    read = partial(number, dev)
    return dict(kind="channel_eq", controls=dict(
        low=read("LowShelfGain", 0.17, 5.7), mid=read("MidGain", 0.24, 4.01),
        high=read("HighShelfGain", 0.17, 5.7), hz=read("MidFrequency", 119.99, 7500.01),
        level=read("Gain", 0.24, 4.01), highpass=flag(dev, "HighpassOn"),
    ))


def saturator(dev, tempo):
    mode = _enum(dev, "Type", 8)
    read = partial(number, dev)
    settings = dict(
        curve=mode, drive_db=read("PreDrive", -36, 36), output_db=read("PostDrive", -36, 0),
        mix=read("DryWet", 0, 1), post=_enum(dev, "PostClip", 3),
        dc=flag(dev, "PreDcFilter"), hq=flag(dev, "Oversampling"),
    )
    if flag(dev, "ColorOn"):
        settings.update(base_db=read("BaseDrive", -36, 36), color_hz=read("ColorFrequency", 29.99999, 18500),
                        width=read("ColorWidth", 0, 1), depth_db=read("ColorDepth", -24, 24))
    if mode == 2:
        settings["threshold_db"] = read("BassShaperThreshold", -50, 0)
    if mode == 7:
        for name in ("Drive", "Lin", "Curve", "Damp", "Period", "Depth"):
            settings["ws_" + name.lower()] = read("Ws" + name, 0, 1)
    return dict(kind="saturator", controls=settings)


def redux(dev, tempo):
    read = partial(number, dev)
    return dict(kind="redux", controls=dict(
        bits=integer(dev, "BitDepth", 16, low=1), hz=read("SampleRate", 20, 40000),
        mix=read("DryWet", 0, 1), jitter=read("Jitter", 0, 1), shape=read("QuantizerShape", 0, 1),
        shift=flag(dev, "QuantizerDcShift"), pre=flag(dev, "EnablePreFilter"),
        post=flag(dev, "EnablePostFilter"), post_offset=read("PostFilterValue", -5, 5),
        eco=flag(dev, "EcoProcessing"),
    ))


def overdrive(dev, tempo):
    return dict(kind="overdrive", controls=dict(
        center_hz=number(dev, "MidFreq", 50, 20000), octaves=number(dev, "BandWidth", .5, 9),
        dynamics=number(dev, "PreserveDynamics", 0, 1), drive=number(dev, "Drive", 0, 100) * .01,
        tone=number(dev, "Tone", 0, 100) * .01, mix=number(dev, "DryWet", 0, 100) * .01,
    ))
