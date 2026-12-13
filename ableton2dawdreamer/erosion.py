"""Read the current Live Erosion device."""

from .live_xml import Parameter, automation_targets, read_controls, flag, number


PARAMETERS = dict(
    active=Parameter("On", flag),
    amount=Parameter("Amount", number, 0, 1),
    frequency_hz=Parameter("Frequency", number, 19.99999, 18000.006),
    filter_width=Parameter("FilterWidth", number, .1, 2.5),
    noise_blend=Parameter("NoiseBlend", number, 0, 1),
    stereo_width=Parameter("StereoWidth", number, 0, 1),
)
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo):
    return {"kind": "erosion", "controls": read_controls(dev, PARAMETERS)}
