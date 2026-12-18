"""Read static EQ Three and Shifter controls from saved Live devices."""

from .live_xml import SYNC_BEATS as SHIFTER_LFO_BEATS
from .live_xml import exact_choice, flag, integer, number, midi_sidechain, require, value

SHIFTER_DELAY_BEATS = SHIFTER_LFO_BEATS[::-1]


def _eq_three(dev, tempo):
    require(dev, {"FlatResponse": "true"})
    slope = exact_choice(dev, "Slope", "0", "1")
    fields = dict(low_hz=number(dev, "FreqLo", 20, 20000), high_hz=number(dev, "FreqHi", 20, 20000))
    if slope == "1":
        fields["steep"] = 1
    for band, switch, gain in (("low", "LowOn", "GainLo"), ("mid", "MidOn", "GainMid"),
                               ("high", "HighOn", "GainHi")):
        state = flag(dev, switch)
        fields[band] = number(dev, gain, 0, 1.996)
        fields[band + "_on"] = state
    return dict(kind="eq_three", controls=fields)


def shifter_fields(dev):
    mode = value(dev, "Global_ShifterMode")
    fields = dict(Global_DryWet="wet", Lfo_DutyCycle="duty", Lfo_Offset="lfo_offset",
                  Lfo_Waveform=("waveform", "EnumEvent"), Lfo_SHWidth="width", Lfo_PhaseOffset="phase_offset")
    if mode == "0":
        fields.update(Pitch_Coarse="pitch", Pitch_Fine="fine", Pitch_WindowSize="window", Lfo_AmountPitch="lfo_amount")
    else:
        fields.update(ModBasedShifting_Fine="fine", Global_Wide=("wide", "BoolEvent"), Lfo_Amount="lfo_amount")
        if mode == "2":
            fields.update(ModBasedShifting_RingMod_Coarse="shift_hz", ModBasedShifting_RingMod_Drive=("drive_on", "BoolEvent"),
                          ModBasedShifting_RingMod_DriveAmount="drive_db")
        else:
            fields["ModBasedShifting_FShift_Coarse"] = "shift_hz"
    if value(dev, "Lfo_SyncOn") == "false":
        fields["Lfo_RateHz"] = "lfo_rate"
    if value(dev, "EnvelopeFollower_On") == "true":
        fields.update(EnvelopeFollower_Attack="attack", EnvelopeFollower_Release="release")
        fields["EnvelopeFollower_AmountPitch" if mode == "0" else "EnvelopeFollower_AmountHz"] = "env_amount"
    if value(dev, "Delay_On") == "true":
        fields.update(Delay_Feedback="feedback", Global_Tone="feedback_tone")
        if value(dev, "Delay_SyncOn") == "false":
            fields["Delay_TimeSeconds"] = "delay_seconds"
    return fields


def _shifter(dev, tempo, *, automation=()):
    midi_mode = integer(dev, "Global_PitchMode", 1)
    route = midi_sidechain(dev) if midi_mode else None
    mode = value(dev, "Global_ShifterMode")
    if mode not in ("0", "1", "2"):
        raise ValueError(f"Shifter/Global_ShifterMode = {mode}")
    pitch = mode == "0"
    fields = dict(wet=number(dev, "Global_DryWet", 0, 1), mode=int(mode))
    if pitch:
        fields.update(pitch=number(dev, "Pitch_Coarse", -24, 24) + number(dev, "Pitch_Fine", -1, 1),
                      window=number(dev, "Pitch_WindowSize", .00999999, .35))
    else:
        if mode == "2":
            if flag(dev, "ModBasedShifting_RingMod_Drive") or "drive_on" in automation:
                fields["drive_on"] = flag(dev, "ModBasedShifting_RingMod_Drive")
                fields["drive_db"] = number(dev, "ModBasedShifting_RingMod_DriveAmount", 0, 24)
            coarse = number(dev, "ModBasedShifting_RingMod_Coarse", 1, 10000)
        else:
            coarse = number(dev, "ModBasedShifting_FShift_Coarse", -10000, 10000)
        fine = number(dev, "ModBasedShifting_Fine", -500, 500)
        fields["shift_hz"] = coarse + fine
        fields["right_offset"] = -2*fine if value(dev, "Global_Wide") == "true" else 0
    if {"fine", "pitch", "shift_hz", "wide"} & set(automation):
        if pitch:
            fields.update(pitch=number(dev, "Pitch_Coarse", -24, 24), fine=number(dev, "Pitch_Fine", -1, 1))
        else:
            fields.update(shift_hz=coarse, fine=fine, right_offset=0, wide=flag(dev, "Global_Wide"))
    limit = 24 if pitch else 5000
    amount = number(dev, "Lfo_AmountPitch" if pitch else "Lfo_Amount", 0, limit)
    if amount or "lfo_amount" in automation:
        wave = integer(dev, "Lfo_Waveform", 9)
        synced = value(dev, "Lfo_SyncOn") == "true"
        spin = value(dev, "Lfo_SpinOn") == "true" and not synced and wave < 8
        if synced:
            division = integer(dev, "Lfo_SyncedRate", len(SHIFTER_LFO_BEATS) - 1)
            rate = tempo / (60 * SHIFTER_LFO_BEATS[division])
        else:
            rate = number(dev, "Lfo_RateHz", .00999999, 50)
        fields.update(duty=number(dev, "Lfo_DutyCycle", -1, 1), lfo_amount=amount,
                      lfo_rate=rate, waveform=wave, lfo_synced=int(synced),
                      phase_offset=0 if spin else number(dev, "Lfo_PhaseOffset", 0, 360),
                      lfo_offset=number(dev, "Lfo_Offset", 0, 360))
        if spin:
            # Live's offline renders for the Spin probes use the same clock on each side.
            number(dev, "Lfo_SpinAmount", 0, .5)
        if wave == 9:
            fields["width"] = number(dev, "Lfo_SHWidth", 0, 1)
    if value(dev, "EnvelopeFollower_On") == "true":
        amt_key = "EnvelopeFollower_AmountPitch" if pitch else "EnvelopeFollower_AmountHz"
        fields.update(env_amount=number(dev, amt_key, -limit, limit),
                      attack=number(dev, "EnvelopeFollower_Attack", .00009999, .03),
                      release=number(dev, "EnvelopeFollower_Release", .00009999, .400001))
    if value(dev, "Delay_On") == "true":
        if value(dev, "Delay_SyncOn") == "true":
            division = integer(dev, "Delay_SyncedTime", len(SHIFTER_DELAY_BEATS) - 1)
            seconds = min(4, SHIFTER_DELAY_BEATS[division] * 60 / tempo)
        else:
            seconds = number(dev, "Delay_TimeSeconds", .00999999, 3)
        fields.update(delay_seconds=seconds, feedback=number(dev, "Delay_Feedback", 0, .99999),
                      feedback_tone=number(dev, "Global_Tone", 300, 22000))
    else:
        require(dev, dict(Delay_Feedback=0, Global_Tone=22000))
    if route:
        route["glide"] = number(dev, "MidiPitch_Glide", 0, 20)
        route["bend_range"] = integer(dev, "MidiPitch_PitchBendRange", 24)
        return dict(kind="shifter_midi", controls=fields, midi_source=route)
    return dict(kind="shifter", controls=fields)


PARSERS = {"FilterEQ3": _eq_three, "Shifter": _shifter}


def parse_effect(dev, tempo):
    parser = PARSERS.get(dev.tag)
    return parser(dev, tempo) if parser is not None else None
