"""Read Tension's string, exciter, body and keyboard from StringStudio."""

from .analog import keyboard, lfo_clock, unit
from .live_xml import flag, integer, number
from .runtime.parameters import TENSION_KNOBS as KNOBS


SWITCHES = "Vibrato Excitator Pickup Damper Termination Body Filter FilterEnvelope LFO".split()
MODULATIONS = {
    name + source + suffix: name[0].lower() + name[1:] + source + "Mod"
    for names, sources, suffix in (
        ("GeoExcitator GeoDamper", ("Kbd", "Vel"), "Modulation"),
        ("ExcitatorParameterX ExcitatorStiffness ExcitatorVelocity TerminationFingerForce", ("Kbd", "Vel"), "Mod"),
        ("DamperMass DamperStiffness DamperVelocity StringDamping StringDecay", ("Kbd",), "Mod"),
        ("FilterCutoffFrequency FilterQFactor", ("Kbd", "LFO", "Env"), "Mod"),
    )
    for name in names.split() for source in sources
}


def tension(dev, tempo):
    patch = keyboard(dev, "tension")
    c = patch["controls"]
    c.update({key: unit(dev, path) for path, key in KNOBS.items()})
    c.update({"use"+name: flag(dev, name+"Toggle") for name in SWITCHES})
    c.update(geoExcitatorAbsolute=flag(dev, "GeoExcitatorAbsolute"),
             geoDamperAbsolute=flag(dev, "GeoDamperAbsolute"), damperGated=flag(dev, "DamperGated"))
    c.update({key: number(dev, path, -1, 1) for path, key in MODULATIONS.items()})
    c["lfoRate"], c["lfoSync"] = lfo_clock(dev, tempo, max_hz=1/.06)
    c.update(excitation=integer(dev, "ExcitatorType", 3), body=integer(dev, "BodyType", 3),
             size=integer(dev, "BodySize", 4), filterMode=integer(dev, "FilterType", 9),
             lfoWave=integer(dev, "LFOWaveShape", 4),
             bendRange=integer(dev, "PitchBendRange", 12))
    for i in (1, 2):
        c[f"ChannelPressureTarget{i}"] = integer(dev, f"ChannelPressureTarget{i}", 12)
        c[f"ChannelPressureRange{i}"] = number(dev, f"ChannelPressureRange{i}", -1, 1)
    c["proportional"] = flag(dev, "PortamentoProportional")
    return patch
