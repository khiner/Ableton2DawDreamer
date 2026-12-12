"""Read the saved Live Pedal effect."""

from .live_xml import Parameter, automation_targets, read_controls, flag, integer, number


PARAMETERS = dict(
    active=Parameter("On", flag),
    mode=Parameter("Type", integer, 2),
    gain=Parameter("Gain", number, 0, 1),
    output_db=Parameter("Output", number, -20, 20),
    bass=Parameter("Bass", number, -1, 1),
    mid=Parameter("Mid", number, -1, 1),
    treble=Parameter("Treble", number, -1, 1),
    mid_shift=Parameter("MidFreq", integer, 2),
    sub=Parameter("Sub", flag),
    wet=Parameter("DryWet", number, 0, 1),
)
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo):
    kind = "pedal_hq" if flag(dev, "Oversampling") else "pedal"
    return {"kind": kind, "controls": read_controls(dev, PARAMETERS)}
