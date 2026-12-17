"""Read Tension's string, exciter, body and keyboard from StringStudio."""

from .analog import keyboard, lfo_rate, unit
from .live_xml import flag, integer, number
from .runtime.parameters import TENSION_KNOBS as KNOBS


def tension(dev, tempo):
    patch = keyboard(dev, "tension")
    c = patch["controls"]
    c.update({key: unit(dev, path) for path, key in KNOBS.items()})
    for name in ("Vibrato", "Excitator", "Pickup", "Damper", "Termination", "Body",
                 "Filter", "FilterEnvelope", "LFO"):
        c["use" + name] = flag(dev, name + "Toggle")
    for field in ("GeoExcitatorAbsolute", "GeoDamperAbsolute", "DamperGated"):
        c[field[0].lower()+field[1:]] = flag(dev, field)
    for controls, sources in (
        ("GeoExcitator GeoDamper ExcitatorParameterX ExcitatorStiffness ExcitatorVelocity TerminationFingerForce",
         ("Kbd", "Vel")),
        ("DamperMass DamperStiffness DamperVelocity StringDamping StringDecay", ("Kbd",)),
        ("FilterCutoffFrequency FilterQFactor", ("Kbd", "LFO", "Env")),
    ):
        for control in controls.split():
            for source in sources:
                field = control + source + "Mod"
                path = field + "ulation" if control.startswith("Geo") else field
                c[field[0].lower()+field[1:]] = number(dev, path, -1, 1)

    c.update(excitation=integer(dev, "ExcitatorType", 3), body=integer(dev, "BodyType", 3),
             size=integer(dev, "BodySize", 4), filterMode=integer(dev, "FilterType", 9),
             lfoWave=integer(dev, "LFOWaveShape", 4),
             lfoRate=lfo_rate(dev, tempo, unit),
             bendRange=integer(dev, "PitchBendRange", 12))
    for i in (1, 2):
        c[f"ChannelPressureTarget{i}"] = integer(dev, f"ChannelPressureTarget{i}", 12)
        c[f"ChannelPressureRange{i}"] = number(dev, f"ChannelPressureRange{i}", -1, 1)
    c["proportional"] = flag(dev, "PortamentoProportional")
    if mono := patch.get("mono_schedule"):
        mono.update(always=not mono["legato"], proportional=bool(c["proportional"]))
    return patch
