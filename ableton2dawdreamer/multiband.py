"""Import the three stereo bands of Multiband Dynamics."""

from .live_xml import Parameter, automation_targets, detector_source, flag, number, read_controls


BANDS = ("Low", "Mid", "High")
PARAMETERS = dict(
    active=Parameter("On", flag),
    low_hz=Parameter("SplitLowMid", number, 29.99999, 3000),
    high_hz=Parameter("SplitMidHigh", number, 300, 15000),
    soft_knee=Parameter("SoftKnee", flag),
    peak=Parameter("EnvelopeIsPeak", flag),
    output_db=Parameter("OutputGain", number, -24, 24),
    amount=Parameter("GlobalAmount", number, 0, 1),
    time_scale=Parameter("GlobalTime", number, .1, 10),
    detector_external=Parameter("SideChain/OnOff", flag),
    detector_gain=Parameter("SideChain/RoutedInput/Volume", number, 0, 16),
    detector_mix=Parameter("SideChain/DryWet", number, 0, 1),
)
for i, band in enumerate(BANDS):
    PARAMETERS.update({
        f"enabled{i}": Parameter("Active" + band, flag),
        f"gain{i}": Parameter("Gain" + band, number, -24, 24),
        f"input{i}": Parameter("InputGain" + band, number, -24, 24),
        f"above{i}": Parameter("AboveThreshold" + band, number, -80, 0),
        f"below{i}": Parameter("BelowThreshold" + band, number, -80, 0),
        f"upper_ratio{i}": Parameter("AboveRatio" + band, number, -1, 1),
        f"lower_ratio{i}": Parameter("BelowRatio" + band, number, -3, 1),
        f"attack{i}": Parameter("Attack" + band, number, .1, 5000.001),
        f"release{i}": Parameter("Release" + band, number, .1, 5000.001),
    })
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo, *, automation=None):
    controls = read_controls(dev, PARAMETERS)
    controls.update(low_split=flag(dev, "SplitLowMidOn"), high_split=flag(dev, "SplitMidHighOn"),
                    listen=flag(dev, "SideListen"))
    for i, band in enumerate(BANDS):
        controls[f"solo{i}"] = flag(dev, "Solo" + band)
    source = detector_source(dev, controls, automation)
    if source:
        return {"kind": "multiband_sc", "controls": controls, "sidechain": source}
    return {"kind": "multiband", "controls": controls}
