"""Grain Delay keeps the time controls live for sync and division changes."""

from .live_xml import Parameter, automation_targets, flag, integer, number, read_controls


PARAMETERS = dict(
    active=Parameter("On", flag),
    spray_ms=Parameter("Spray", number, 0, 500),
    frequency_hz=Parameter("Freq", number, 1, 150),
    pitch=Parameter("Pitch", number, -36, 12),
    random_pitch=Parameter("RandomPitch", number, 0, 161.2),
    feedback=Parameter("Feedback", number, 0, .95),
    wet=Parameter("NewDryWet", number, 0, 1),
    sync=Parameter("SyncMode", flag),
    division=Parameter("BeatDelayEnum", integer, 7),
    offset=Parameter("BarDelayOffset", number, -.3331, .3331),
    milliseconds=Parameter("MsDelay", number, 1, 128),
)
AUTOMATION = automation_targets(PARAMETERS)


def parse_effect(dev, tempo):
    controls = read_controls(dev, PARAMETERS)
    controls["beat_seconds"] = 60 / tempo
    return {"kind": "grain_delay", "controls": controls}
