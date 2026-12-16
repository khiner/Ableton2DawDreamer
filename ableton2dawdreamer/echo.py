"""Read Echo's timing, feedback loop, modulation and character controls."""

from .live_xml import Parameter, automation_targets, flag, integer, number, read_controls


PARAMETERS = dict(
    active=Parameter("On", flag),
    linked=Parameter("Delay_TimeLink", flag),
    repitch=Parameter("Delay_Repitch", flag),
    smoothing=Parameter("Delay_RepitchSmoothingTime", number, .0099999, 1),
    feedback=Parameter("Feedback", number, 0, 1.5),
    invert=Parameter("FeedbackInvert", flag),
    mode=Parameter("ChannelMode", integer, 2),
    input_db=Parameter("InputGain", number, -40, 40),
    output_gain=Parameter("OutputGain", number, 0, 4),
    clip_dry=Parameter("Clipper_Dry", flag),
    gate=Parameter("Gate_On", flag),
    gate_db=Parameter("Gate_Threshold", number, -60, 0),
    gate_release=Parameter("Gate_Release", number, .0001, 3),
    duck=Parameter("Ducking_On", flag),
    duck_db=Parameter("Ducking_Threshold", number, -60, 0),
    duck_release=Parameter("Ducking_Release", number, .02, 1.5),
    filter_on=Parameter("Filter_On", flag),
    highpass_hz=Parameter("Filter_HighPassFrequency", number, 20, 20000.11),
    highpass_res=Parameter("Filter_HighPassResonance", number, 0, .3),
    lowpass_hz=Parameter("Filter_LowPassFrequency", number, 20, 20000.11),
    lowpass_res=Parameter("Filter_LowPassResonance", number, 0, .3),
    waveform=Parameter("Modulation_Waveform", integer, 5),
    rate_hz=Parameter("Modulation_Frequency", number, .01, 40.001),
    sync_lfo=Parameter("Modulation_Sync", flag),
    lfo_division=Parameter("Modulation_SyncedRate", number, 0, 21),
    phase=Parameter("Modulation_PhaseOffset", number, 0, 180),
    envelope=Parameter("Modulation_EnvelopeMix", number, 0, 1),
    time_amount=Parameter("Modulation_AmountDelay", number, 0, 1),
    filter_amount=Parameter("Modulation_AmountFilter", number, 0, 1),
    times_four=Parameter("Modulation_AmountDelayTimesFour", flag),
    reverb=Parameter("Reverb_Level", number, 0, 1),
    decay=Parameter("Reverb_Decay", number, 0, 1),
    location=Parameter("Reverb_Location", integer, 2),
    noise=Parameter("Noise_On", flag),
    noise_amount=Parameter("Noise_Amount", number, 0, 1),
    noise_type=Parameter("Noise_Type", number, 0, 1),
    wobble=Parameter("Wobble_On", flag),
    wobble_amount=Parameter("Wobble_Amount", number, 0, 1),
    wobble_type=Parameter("Wobble_Type", number, 0, 1),
    width=Parameter("StereoWidth", number, 0, 2),
    wet=Parameter("DryWet", number, 0, 1),
)
for i, side in enumerate("LR"):
    PARAMETERS.update({
        f"sync{i}": Parameter("Delay_Sync" + side, flag),
        f"seconds{i}": Parameter("Delay_Time" + side, number, .001, 2.5),
        f"division{i}": Parameter("Delay_SyncedDivision" + side, number, -6, 0),
        f"sixteenths{i}": Parameter("Delay_SyncedSixteenth" + side, number, 1, 16),
        f"grid{i}": Parameter("Delay_SyncMode" + side, integer, 3),
        f"offset{i}": Parameter("Delay_Offset" + side, number, -.330001, .330001),
    })
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo):
    controls = read_controls(dev, PARAMETERS)
    controls.update(beat_seconds=60 / tempo, mix_mode=integer(dev, "DryWetMode", 2))
    return {"kind": "echo", "controls": controls}
