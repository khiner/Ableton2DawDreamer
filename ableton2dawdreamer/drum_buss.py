"""Import Live Drum Buss and its Arrangement automation targets."""

from .live_xml import Parameter, automation_targets, read_controls, flag, integer, number


PARAMETERS = dict(
    active=Parameter("On", flag),
    comp=Parameter("EnableCompression", flag),
    drive=Parameter("DriveAmount", number, 0, 1),
    drive_type=Parameter("DriveType", integer, 2),
    crunch=Parameter("CrunchAmount", number, 0, 1),
    damp_hz=Parameter("DampingFrequency", number, 500, 20000),
    transients=Parameter("TransientShaping", number, -1, 1),
    boom_hz=Parameter("BoomFrequency", number, 30, 90),
    boom=Parameter("BoomAmount", number, 0, 1),
    decay=Parameter("BoomDecay", number, 0, 1),
    audition=Parameter("BoomAudition", flag),
    trim=Parameter("InputTrim", number, .00031622, 1),
    gain=Parameter("OutputGain", number, .00999999, 1.412538),
    wet=Parameter("DryWet", number, 0, 1),
)
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo):
    return {"kind": "drum_buss", "controls": read_controls(dev, PARAMETERS)}
