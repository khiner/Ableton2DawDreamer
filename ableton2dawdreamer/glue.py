"""Import Live's Glue Compressor controls and detector routing."""

from .live_xml import Parameter, automation_targets, read_controls, flag, integer, number, sidechain_source, value


PARAMETERS = dict(
    active=Parameter("On", flag),
    threshold_db=Parameter("Threshold", number, -40, 0),
    range_db=Parameter("Range", number, 0, 70),
    makeup_db=Parameter("Makeup", number, 0, 20),
    attack=Parameter("Attack", integer, 6),
    ratio=Parameter("Ratio", integer, 2),
    release=Parameter("Release", integer, 6),
    wet=Parameter("DryWet", number, 0, 1),
    soft_clip=Parameter("PeakClipIn", flag),
    detector_external=Parameter("SideChain/OnOff", flag),
    detector_gain=Parameter("SideChain/RoutedInput/Volume", number, 0, 16),
    detector_mix=Parameter("SideChain/DryWet", number, 0, 1),
    detector_eq=Parameter("SideChainEq/On", flag),
    detector_mode=Parameter("SideChainEq/Mode", integer, 5),
    detector_hz=Parameter("SideChainEq/Freq", number, 30, 15000),
    detector_q=Parameter("SideChainEq/Q", number, .1, 12),
    detector_db=Parameter("SideChainEq/Gain", number, -15, 15),
)
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo, *, automation=None):
    oversample = flag(dev, "Oversample")
    controls = read_controls(dev, PARAMETERS)
    route = value(dev, "SideChain/RoutedInput/Routable/Target")
    switches = (automation or {}).get("detector_external", ())
    mapped = value(dev, "SideChain/OnOff/KeyMidi/Channel", "") == "16"
    may_use_key = mapped or controls["detector_external"] or any(point[1] for point in switches)
    source = sidechain_source(dev) if may_use_key and route != "AudioIn/None" else None
    controls["listen"] = flag(dev, "SideChainListen")
    kind = "glue" + ("_sc" if source else "") + ("_os" if oversample else "")
    effect = {"kind": kind, "controls": controls}
    if source:
        effect["sidechain"] = source
    return effect
