"""Read the saved Live Dynamic Tube effect."""

from .live_xml import Parameter, automation_targets, read_controls, flag, integer, number


PARAMETERS = dict(
    active=Parameter("On", flag),
    mode=Parameter("Type", integer, 2),
    drive_db=Parameter("PreDrive", number, -15, 15),
    output_db=Parameter("PostDrive", number, -15, 15),
    bias=Parameter("Bias", number, 0, 1),
    envelope=Parameter("AutoBias", number, -3, 3),
    attack_ms=Parameter("AutoBiasAttack", number, 1, 400),
    release_ms=Parameter("AutoBiasRelease", number, 1, 1500),
    tone=Parameter("Tone", number, -1, 1),
    wet=Parameter("DryWet", number, 0, 1),
)
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo):
    kind = "dynamic_tube_hq" if integer(dev, "Oversampling", 1) else "dynamic_tube"
    return {"kind": kind, "controls": read_controls(dev, PARAMETERS)}
