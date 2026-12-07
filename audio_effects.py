"""Dispatch saved Live audio effects to their device parsers."""

import fx_delaylimit
import fx_eqshift
import temporal
import tonal

_PARSERS = {
    "Delay": temporal.delay,
    "Reverb": temporal.reverb,
    "Chorus2": temporal.chorus,
    "AutoPan2": temporal.auto_pan,
    "Gate": temporal.dynamics,
    "Compressor2": temporal.dynamics,
    "StereoGain": tonal.utility,
    "Eq8": tonal.eq8,
    "AutoFilter2": tonal.auto_filter,
    "ChannelEq": tonal.channel_eq,
    "Saturator": tonal.saturator,
    "Redux2": tonal.redux,
    "FilterDelay": fx_delaylimit.filter_delay,
    "Limiter": fx_delaylimit.limiter,
    **fx_eqshift.PARSERS,
    "PhaserNew": temporal.flanger,
    "Overdrive": tonal.overdrive,
}


def parse_effect(dev, tempo):
    parser = _PARSERS.get(dev.tag)
    return parser(dev, tempo) if parser is not None else None
