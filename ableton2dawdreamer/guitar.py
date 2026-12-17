"""Live's guitar amplifier and speaker controls."""

from .live_xml import Parameter, automation_targets, flag, integer, number, read_controls


_COMMON = dict(active=Parameter("On", flag), dual=Parameter("DualMono", flag),
               wet=Parameter("DryWet", number, 0, 1))
_PARAMETERS = {
    "Amp": dict(_COMMON, model=Parameter("AmpType", integer, 6), **{
        key.lower(): Parameter(key, number, 0, 10)
        for key in ("Gain", "Bass", "Middle", "Treble", "Presence", "Volume")
    }),
    "Cabinet": dict(_COMMON, speaker=Parameter("CabinetType", integer, 4),
                    position=Parameter("MicrophonePosition", integer, 2),
                    dynamic=Parameter("MicrophoneTypeSwitch", flag)),
}
AUTOMATION = {tag: automation_targets(params) for tag, params in _PARAMETERS.items()}


def parse_effect(dev, tempo):
    return dict(kind=dev.tag.lower(), controls=read_controls(dev, _PARAMETERS[dev.tag]))
