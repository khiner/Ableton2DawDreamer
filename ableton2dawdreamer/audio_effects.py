"""Dispatch saved Live audio effects to their device parsers."""

from .physical import corpus
from .live_xml import automation_targets, value
from . import (drum_buss, dynamic_tube, echo, erosion, fx_delaylimit, fx_eqshift, glue, guitar,
               grain_delay, multiband, pedal, resonators, temporal, tonal)

_AUTOMATED = {"GlueCompressor": glue, "Pedal": pedal, "Resonator": resonators,
              "DrumBuss": drum_buss, "Tube": dynamic_tube, "Erosion2": erosion,
              "Echo": echo, "GrainDelay": grain_delay, "MultibandDynamics": multiband}
AUTOMATION = {tag: module.AUTOMATION for tag, module in _AUTOMATED.items()}
AUTOMATION.update(guitar.AUTOMATION)

_PARSERS = {
    "Amp": guitar.parse_effect, "Cabinet": guitar.parse_effect,
    "Corpus": corpus,
    "Delay": temporal.delay,
    "Reverb": temporal.reverb,
    "Chorus2": temporal.chorus,
    "AutoPan2": temporal.auto_pan,
    "Gate": temporal.dynamics,
    "Compressor2": temporal.dynamics,
    "StereoGain": tonal.utility,
    "Eq8": tonal.eq8,
    "AutoFilter2": tonal.auto_filter,
    "ChannelEq": tonal.channel_eq,
    "Saturator": tonal.saturator,
    "Redux2": tonal.redux,
    "FilterDelay": fx_delaylimit.filter_delay,
    "Limiter": fx_delaylimit.limiter,
    **fx_eqshift.PARSERS,
    "PhaserNew": temporal.flanger,
    "Overdrive": tonal.overdrive,
    **{tag: module.parse_effect for tag, module in _AUTOMATED.items()},
}


def parse_effect(dev, tempo, *, automation=None):
    parser = _PARSERS.get(dev.tag)
    if dev.tag in ("GlueCompressor", "MultibandDynamics", "Eq8", "AutoFilter2", "Saturator", "Reverb",
                   "Chorus2", "Delay", "Gate", "Compressor2", "Shifter", "PhaserNew"):
        automation = automation or {}
        return parser(dev, tempo, automation=automation)
    return parser(dev, tempo) if parser is not None else None


# Older effects use a shared, latency-compensated bypass. Newer effects
# include the switch in their DSP (some also stop or reset their clocks).
_FIELDS = {
    "StereoGain": {"MidSideBalance": "ms_balance", "Gain": "level", "Balance": "balance", "StereoWidth": "width",
                   "ChannelMode": ("input_mode", "EnumEvent"), "Mono": ("mono", "BoolEvent"),
                   "PhaseInvertL": ("invert_l", "BoolEvent"), "PhaseInvertR": ("invert_r", "BoolEvent"),
                   "Mute": ("mute", "BoolEvent"), "BassMono": ("bass_mono", "BoolEvent"),
                   "BassMonoFrequency": "bass_hz", "DcFilter": ("dc_filter", "BoolEvent")},
    "Reverb": automation_targets(temporal.REVERB) | {
        path: (key, "BoolEvent") for key, (path, _, _) in temporal.ROOM_SWITCHES.items()},
    "Chorus2": {"Mode": ("mode", "EnumEvent"), "Amount": "amount", "Width": "width", "Rate": "rate",
                "Feedback": "feedback", "InvertFeedback": ("invert_feedback", "BoolEvent"),
                "Warmth": "warmth", "DryWet": "wet", "OutputGain": "output"},
    "Saturator": automation_targets(tonal.SATURATOR | tonal.COLOR | tonal.BASS | tonal.SHAPER)
                 | {"ColorOn": ("color", "BoolEvent")},
    "Overdrive": automation_targets(tonal.OVERDRIVE),
    "ChannelEq": automation_targets(tonal.CHANNEL_EQ),
    "Redux2": automation_targets(tonal.REDUX),
    "Limiter": {"Gain": "gain_db", "Ceiling": "ceiling_db", "LinkAmount": "link",
                "AutoRelease": ("auto_release", "BoolEvent"), "Release": "release_ms"},
    "FilterEQ3": {"FreqLo": "low_hz", "FreqHi": "high_hz", "Slope": ("steep", "EnumEvent"),
                  "GainLo": "low", "GainMid": "mid", "GainHi": "high", "LowOn": ("low_on", "BoolEvent"),
                  "MidOn": ("mid_on", "BoolEvent"), "HighOn": ("high_on", "BoolEvent")},
    "Compressor2": {"Ratio": "ratio", "Gain": "gain_db", "Knee": "knee_db", "DryWet": "wet",
                    "Model": ("rms", "EnumEvent"), "AutoReleaseControlOnOff": ("auto_release", "BoolEvent"),
                    "GainCompensation": ("auto_makeup", "BoolEvent")},
    "Gate": {"Hold": "hold", "Return": "hysteresis", "Gain": "floor_db", "FlipMode": ("flip", "EnumEvent")},
    "AutoFilter2": automation_targets(tonal.FILTER | tonal.FOLLOWER) | {
        "Filter_MorphSlope": ("morph_slope", "EnumEvent"), "Filter_Slope": ("slope", "EnumEvent"),
        "Lfo_Waveform": ("wave", "EnumEvent"), "Lfo_Phase": "phase", "Lfo_PhaseOffset": "offset"},
}


def automation_fields(device):
    tag = device.tag
    if tag in AUTOMATION:
        return AUTOMATION[tag]
    if tag not in _PARSERS or tag == "Corpus":
        return None
    fields = dict(_FIELDS.get(tag, {}), On=("active", "BoolEvent"))
    if tag == "Eq8":
        fields.update(tonal.eq8_fields(device))
    if tag in ("Gate", "Compressor2", "AutoFilter2"):
        if tag != "AutoFilter2":
            fields.update(Attack="attack", Release="release", Threshold="threshold")
        elif value(device, "Lfo_TimeMode", "0") == "0":
            fields["Lfo_Frequency"] = "rate"
        if tag == "AutoFilter2" and value(device, "Lfo_StereoMode", "0") == "1":
            fields["Lfo_Spin"] = "spin"
        prefix = "SideChainEq/" if tag == "Gate" else "SideChainEq_"
        fields.update({prefix+"On": ("detector_eq", "BoolEvent"), prefix+"Mode": ("detector_mode", "EnumEvent"),
                       prefix+"Freq": "detector_hz", prefix+"Q": "detector_q", prefix+"Gain": "detector_db"})
        if value(device, "SideChain/OnOff", "false") == "true":
            fields.update({"SideChain/RoutedInput/Volume": "detector_gain", "SideChain/DryWet": "detector_mix"})
            if tag == "AutoFilter2":
                fields["SideChainListen"] = ("listen", "BoolEvent")
    if tag in ("Delay", "AutoPan2"):
        fields.update(Modulation_Waveform=("waveform", "EnumEvent"))
        if value(device, "Modulation_TimeMode", "0") == "0":
            fields["Modulation_Frequency"] = "rate" if tag == "AutoPan2" else "modulation_rate"
    if tag == "AutoPan2":
        fields.update(Modulation_Amount="amount", Modulation_Invert=("invert", "BoolEvent"),
                      Modulation_PhaseOffset="phase_offset", AttackTime="attack")
        if value(device, "Mode") == "1":
            fields.update(TremoloWaveformShape="shape", VintageMode=("vintage", "BoolEvent"),
                          HarmonicMode=("harmonic", "BoolEvent"))
        else:
            fields["PanningWaveformShape"] = "shape"
            if value(device, "Modulation_StereoMode") == "1":
                fields["Modulation_Spin"] = "spin"
            else:
                fields["Modulation_Phase"] = "phase"
    if tag == "PhaserNew":
        fields.update(Modulation_Amount="amount", Modulation_PhaseOffset="phase", Modulation_LfoBlend="lfo_blend",
                      ModulationBlend="mod_blend", Feedback="feedback", Warmth="warmth", SafeBassFrequency="safe_bass",
                      InvertWet=("invert", "BoolEvent"), DryWet="wet", OutputGain="level")
        if value(device, "Mode") == "0":
            fields.update(Notches="notch_count", CenterFrequency="cutoff", Spread="spread")
        else:
            fields["DoublerDelayTime" if value(device, "Mode") == "2" else "FlangerDelayTime"] = "seconds"
        for suffix in ("", "2"):
            if value(device, "Modulation_Sync"+suffix) == "false":
                fields["Modulation_Frequency"+suffix] = "rate"+suffix
        if value(device, "Modulation_EnvelopeEnabled") == "true":
            fields.update(Modulation_EnvelopeAmount="env_amount", Modulation_EnvelopeAttack="env_attack",
                          Modulation_EnvelopeRelease="env_release")
        if value(device, "Modulation_SpinEnabled") == "true":
            fields["Modulation_Spin"] = "spin"
    if tag == "Shifter":
        fields.update(fx_eqshift.shifter_fields(device))
    if device.tag == "Delay":
        fields.update(Filter_On=("filter_on", "BoolEvent"), Filter_Frequency="filter_hz",
                      Filter_Bandwidth="filter_width", Modulation_Morph="morph",
                      DelayLine_PingPong=("ping_pong", "BoolEvent"), DelayLine_SmoothingMode=("transition", "EnumEvent"))
        fields |= {"Feedback": "feedback", "DryWet": "wet", "Freeze": ("freeze", "BoolEvent"),
                  "Modulation_AmountTime": "time_amount", "Modulation_AmountFilter": "filter_amount"}
        linked = value(device, "DelayLine_Link") == "true"
        for side, suffix in (("L", ""), ("R", "_right")):
            source = "L" if linked else side
            if value(device, "DelayLine_Sync"+source) == "true":
                fields["DelayLine_Offset"+side] = "sync_offset"+suffix
                if source == side:
                    fields["DelayLine_SyncedSixteenth"+side] = ("sync_division"+suffix, "EnumEvent")
            elif source == side:
                fields["DelayLine_Time"+side] = "seconds"+suffix
        return fields
    if device.tag == "FilterDelay":
        taps = [i for i in range(1, 4) if value(device, f"On{i}") == "true"]
        fields["DryVolume"] = "dry"
        for i in taps:
            suffix = "" if len(taps) == 1 else f"_{i}"
            tap_fields = {"Pan": "pan", "Volume": "level", "Feedback": "feedback"}
            if value(device, f"FilterOn{i}") == "true":
                tap_fields.update(MidFreq="hz", BandWidth="octaves")
            if value(device, f"DelayTimeSwitch{i}") == "false":
                tap_fields["DelayTime"] = "milliseconds"
            else:
                fields[f"BeatDelayEnum{i}"] = ("sync_division" + suffix, "EnumEvent")
                tap_fields["BeatDelayOffset"] = "sync_offset"
            fields.update({f"{field}{i}": control + suffix for field, control in tap_fields.items()})
        return fields
    return fields
