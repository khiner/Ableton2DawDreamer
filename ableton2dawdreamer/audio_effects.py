"""Dispatch saved Live audio effects to their device parsers."""

from .physical import corpus
from . import (drum_buss, dynamic_tube, echo, erosion, fx_delaylimit, fx_eqshift, glue, guitar,
               grain_delay, multiband, pedal, resonators, temporal, tonal)

_AUTOMATED = {"GlueCompressor": glue, "Pedal": pedal, "Resonator": resonators,
              "DrumBuss": drum_buss, "Tube": dynamic_tube, "Erosion2": erosion,
              "Echo": echo, "GrainDelay": grain_delay, "MultibandDynamics": multiband}
AUTOMATION = {tag: module.AUTOMATION for tag, module in _AUTOMATED.items()}
AUTOMATION.update(guitar.AUTOMATION)

_PARSERS = {
    "Amp": guitar.parse_effect, "Cabinet": guitar.parse_effect,
    "Corpus": corpus,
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
    **{tag: module.parse_effect for tag, module in _AUTOMATED.items()},
}


def parse_effect(dev, tempo, *, automation=None):
    parser = _PARSERS.get(dev.tag)
    if dev.tag in ("GlueCompressor", "MultibandDynamics"):
        return parser(dev, tempo, automation=automation)
    return parser(dev, tempo) if parser is not None else None
