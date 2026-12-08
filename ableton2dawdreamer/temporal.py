"""Static Live time, modulation and dynamics effect profiles."""

import math
from functools import partial

from .live_xml import (DELAY_SIXTEENTHS, SYNC_BEATS, checked_tempo, detector_eq, detector_input,
                       flag, integer, number, require, sidechain_source, value)


def _choice(dev, key, *options):
    # These saved enums accept Live's float-form values within tolerance.
    raw = value(dev, key)
    try:
        numeric = float(raw)
    except ValueError:
        numeric = math.nan
    for option in options:
        if raw == str(option) or (
            isinstance(option, (int, float)) and math.isclose(numeric, option, rel_tol=1e-6)
        ):
            return option
    raise ValueError(f"{dev.tag}/{key} = {raw} (requires one of {options})")


def _fixed(dev, **fields):
    for key, expected in fields.items():
        _choice(dev, key, expected)


def _beat_seconds(tempo):
    return 60 / checked_tempo(tempo)


def _modulation_clock(dev, tempo, mode, *, pan=False):
    if mode == 0:
        bounds = (.1, 60.001) if pan else (.01, 100)
        return number(dev, "Modulation_Frequency", *bounds), 0
    if mode == 1:
        bounds = (.1, 200) if pan else (.01, 10)
        return 1 / number(dev, "Modulation_Time", *bounds), 0
    # Auto Pan retains the beat-grid rate even in sixteenths mode.
    if pan or mode == 5:
        division = _choice(dev, "Modulation_SyncedRate", *range(len(SYNC_BEATS))) if pan else None
        beat = _beat_seconds(tempo)
        sync_base = 1 / (beat * SYNC_BEATS[division]) if division is not None else 0
        if mode == 5:
            sixteenth = _choice(dev, "Modulation_Sixteenth", *range(1, 65))
            return 4 / (beat * sixteenth), sync_base
        return sync_base * {2: 1, 3: 1.5, 4: 2/3}[mode], sync_base
    division = _choice(dev, "Modulation_SyncedRate", 14, 15, 16)
    return 1 / (_beat_seconds(tempo) * SYNC_BEATS[division] * {2: 1, 3: 2/3, 4: 3/2}[mode]), 0


def delay(dev, tempo):
    choice = partial(_choice, dev)
    read = partial(number, dev)
    choice("DelayLine_CompatibilityMode", 0)

    def delay_seconds(side, offset_side):
        if not flag(dev, f"DelayLine_Sync{side}"):
            return read(f"DelayLine_Time{side}", 0.001, 5)
        index = choice(f"DelayLine_SyncedSixteenth{side}", *range(len(DELAY_SIXTEENTHS)))
        offset = read(f"DelayLine_Offset{offset_side}", -0.5, 0.5)
        seconds = DELAY_SIXTEENTHS[index] * _beat_seconds(tempo) / 4 * (1 + offset)
        if not 0.001 <= seconds <= 5:
            raise ValueError(f"Delay time {seconds}s outside 0.001 to 5 seconds")
        return seconds

    linked = flag(dev, "DelayLine_Link")
    seconds = delay_seconds("L", "L")
    seconds_right = delay_seconds("L" if linked else "R", "R")
    filtered = flag(dev, "Filter_On")
    feedback = read("Feedback", 0, 0.95)
    wet = read("DryWet", 0, 1)
    settings = {
        "seconds": seconds,
        "seconds_right": 0 if linked and seconds_right == seconds else seconds_right,
        "ping_pong": flag(dev, "DelayLine_PingPong"),
        "transition": choice("DelayLine_SmoothingMode", 0, 1, 2),
        "freeze": flag(dev, "Freeze"),
        "feedback": feedback,
        "wet": wet,
        "equal_power": choice("DryWetMode", 0, 1),
    }
    if filtered:
        settings.update(
            filter_on=1, filter_hz=read("Filter_Frequency", 20, 20000),
            filter_width=read("Filter_Bandwidth", 0.5, 9),
        )
    time_amount = read("Modulation_AmountTime", 0, 1)
    filter_amount = read("Modulation_AmountFilter", 0, 1)
    settings.update(time_amount=time_amount, filter_amount=filter_amount)
    if time_amount or filter_amount:
        rate, _ = _modulation_clock(dev, tempo, choice("Modulation_TimeMode", *range(6)))
        if not .001 <= rate <= 200:
            raise ValueError(f"Delay LFO rate {rate:g} Hz outside 0.001 to 200 Hz")
        settings.update(
            modulation_rate=rate,
            waveform=choice("Modulation_Waveform", *range(7)),
            morph=read("Modulation_Morph", 0, 1),
        )
    return {"kind": "delay", "controls": settings}


def auto_pan(dev, tempo):
    choice = partial(_choice, dev)
    read = partial(number, dev)
    mode = choice("Mode", 0, 1)
    _fixed(dev, DynamicFrequencyModulation=0)
    waveform = choice("Modulation_Waveform", *range(9))
    spin_mode = choice("Modulation_StereoMode", 0, 1)
    time_mode = choice("Modulation_TimeMode", *range(6))
    hz, sync_base = _modulation_clock(dev, tempo, time_mode, pan=True)
    offset = read("Modulation_PhaseOffset", 0, 360)
    controls = {
        "rate": hz,
        "amount": read("Modulation_Amount", 0, 1),
        "phase": read("Modulation_Phase", 0, 360) if not mode and not spin_mode else 0,
        "phase_offset": offset if time_mode >= 2 or waveform >= 6 else 0,
        "invert": flag(dev, "Modulation_Invert"),
        "tremolo": mode,
        "pause_in_silence": int(time_mode != 2),
        "sync_base": sync_base,
        "waveform": waveform,
        "shape": read("TremoloWaveformShape", -1, 1) if mode else read("PanningWaveformShape", 0, 1),
        "spin": read("Modulation_Spin", 0, .5) if spin_mode and not mode else 0,
        "attack": read("AttackTime", 0, 5),
    }
    if mode:
        for label, field in (("harmonic", "HarmonicMode"), ("vintage", "VintageMode")):
            if flag(dev, field):
                controls[label] = 1
    return {"kind": "auto_pan", "controls": controls}


def chorus(dev, tempo):
    read = partial(number, dev)
    _fixed(dev, Shaping=0, HighpassEnabled="false", VibratoOffset=0, ChorusDelayTime=1, ChorusTapCount=0)
    return {"kind": "chorus_ensemble", "controls": {
        "mode": _choice(dev, "Mode", 0, 1, 2),
        "width": read("Width", 0, 1),
        "feedback": read("Feedback", 0, .99) * (-1 if flag(dev, "InvertFeedback") else 1),
        "warmth": read("Warmth", 0, 1),
        "rate": read("Rate", 0.1, 15),
        "amount": read("Amount", 0, 1),
        "output": read("OutputGain", 0, 2),
        "wet": read("DryWet", 0, 1),
        "restart_on_signal": 1,
    }}


def reverb(dev, tempo):
    read = partial(number, dev)
    enabled = partial(flag, dev)
    _fixed(dev, StereoSeparationOnDrySignal="false", HighFilterType=0)
    pre = read("PreDelay", 0.5, 250) / 1000
    decay = read("DecayTime", 200, 60000) / 1000
    return {"kind": "reverb", "controls": {
        "room_size": read("RoomSize", .22, 500),
        "quality": _choice(dev, "RoomType", 0, 1, 2, 3),
        "low_cut": enabled("BandLowOn"),
        "high_cut": enabled("BandHighOn"),
        "filter_hz": read("BandFreq", 20, 20000),
        "filter_width": read("BandWidth", .5, 9),
        "bass_hz": read("ShelfLoFreq", 20, 20000),
        "bass_decay": read("ShelfLoGain", .2 - 1e-7, 1) if enabled("ShelfLowOn") else 1,
        "treble_hz": read("ShelfHiFreq", 20, 20000),
        "treble_decay": read("ShelfHiGain", .2 - 1e-7, 1) if enabled("ShelfHighOn") else 1,
        "spacing": read("DiffuseDelay", 0, 1),
        "diffusion": read("AllPassGain", 0, 1),
        "density": read("AllPassSize", .04999, 1),
        "spin_hz": read("EarlyReflectModFreq", .01, 10),
        "spin_depth": read("EarlyReflectModDepth", 0, 100) if enabled("SpinOn") else 0,
        "mod_hz": read("SizeModFreq", .00999, 10),
        "mod_depth": read("SizeModDepth", 0, 4.01) if enabled("ChorusOn") else 0,
        "freeze": enabled("FreezeOn"),
        "freeze_flat": enabled("FlatOn"),
        "freeze_cut": enabled("CutOn"),
        "predelay": pre,
        "decay": decay,
        "wet": read("MixDirect", 0, 1),
        "stereo_width": read("StereoSeparation", 0, 120) / 100,
        "early_gain": read("MixReflect", 0, 2) / 1.12201846,
        "diffuse_gain": read("MixDiffuse", 0, 2) / 1.25892544,
    }}


def dynamics(dev, tempo):
    gate = dev.tag == "Gate"
    choice = partial(_choice, dev)
    read = partial(number, dev)
    _fixed(dev, SideListen="false", Live8LegacyMode="false")
    source = sidechain_source(dev) if flag(dev, "SideChain/OnOff") else None
    settings = {
        "threshold": read("Threshold", 0.00031, 2),
        "attack": read("Attack", 0.00999, 1000),
        "release": read("Release", 0.09999, 3000),
    }
    lookahead = (0, 1.5 if gate else 1, 10)[choice("LookAhead", 0, 1, 2)]
    if lookahead:
        settings["lookahead_ms"] = lookahead
    if gate:
        if choice("FlipMode", 0, 1):
            settings["flip"] = 1
        settings.update(
            hold=read("Hold", 1, 1500), hysteresis=read("Return", 0, 24), floor_db=read("Gain", -75, 0),
        )
    else:
        if flag(dev, "AutoReleaseControlOnOff"):
            settings["auto_release"] = 1
        if not flag(dev, "LogEnvelope"):
            settings["linear_envelope"] = 1
        if flag(dev, "GainCompensation"):
            settings["auto_makeup"] = 1
        settings.update(
            ratio=read("Ratio", 1, 100), gain_db=read("Gain", -36, 36), rms=choice("Model", 0, 1),
            knee_db=read("Knee", 0, 24), wet=read("DryWet", 0, 1),
        )
    prefix = "SideChainEq/" if gate else "SideChainEq_"
    if flag(dev, prefix + "On"):
        settings.update(detector_eq(dev, prefix, choice(prefix + "Mode", *range(6))))
    kind = "gate" if gate else "compressor"
    if source:
        settings.update(detector_input(dev))
        return {"kind": kind + "_sidechain", "controls": settings, "sidechain": source}
    return {"kind": kind, "controls": settings}


def flanger(dev, tempo):
    require(dev, {"Modulation_Waveform": 0, "Modulation_DutyCycle": 0})

    def control(key, low, high):
        # Live may round a saved endpoint just outside its nominal range.
        return min(high, max(low, number(dev, key, low - 1e-8, high + 1e-8)))

    def choice(key, high):
        bounded = control(key, 0, high)
        if bounded in (0, high):
            return int(bounded)
        return integer(dev, key, high)

    def lfo_rate(suffix, synced):
        if not synced:
            return control("Modulation_Frequency" + suffix, 0.01, 40)
        if not math.isfinite(tempo) or tempo <= 0:
            raise ValueError(f"{dev.tag} requires a finite positive tempo")
        division = choice("Modulation_SyncedRate" + suffix, 15)
        return tempo / (60 * SYNC_BEATS[division])

    mode = choice("Mode", 2)
    blend = control("Modulation_LfoBlend", 0, 1)
    env = flag(dev, "Modulation_EnvelopeEnabled")
    sync, sync2 = (flag(dev, "Modulation_Sync" + suffix) for suffix in ("", "2"))
    spin_enabled = flag(dev, "Modulation_SpinEnabled")
    return dict(kind="flanger", controls=dict(
        mode=mode,
        seconds=(control("DoublerDelayTime", 0.001, 0.25) if mode == 2 else
                 control("FlangerDelayTime", 0.001, 0.008) if mode == 1 else 0.0025),
        notch_count=choice("Notches", 42) if mode == 0 else 2,
        cutoff=control("CenterFrequency", 20, 20000) if mode == 0 else 400,
        spread=control("Spread", 0, 2) if mode == 0 else 0,
        amount=control("Modulation_Amount", 0, 1),
        sync=sync, sync2=sync2,
        spin_enabled=spin_enabled,
        rate=lfo_rate("", sync), rate2=lfo_rate("2", sync2) if blend else 1,
        phase=control("Modulation_PhaseOffset", 0, 360),
        spin=control("Modulation_Spin", -1, 1) if spin_enabled else 0,
        lfo_blend=blend, mod_blend=control("ModulationBlend", 0, 1),
        env_amount=control("Modulation_EnvelopeAmount", -1, 1) if env else 0,
        env_attack=control("Modulation_EnvelopeAttack", 0, 10) if env else 0.001,
        env_release=control("Modulation_EnvelopeRelease", 0, 10) if env else 0.12,
        feedback=control("Feedback", -0.99, 0.99), warmth=control("Warmth", 0, 1),
        safe_bass=control("SafeBassFrequency", 4.99999, 3000),
        invert=flag(dev, "InvertWet"),
        wet=control("DryWet", 0, 1), level=control("OutputGain", 0, 2),
    ))
