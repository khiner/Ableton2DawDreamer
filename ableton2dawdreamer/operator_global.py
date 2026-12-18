"""Read the global controls shared by the expanded Operator voices."""

from functools import partial
import math

from .live_xml import integer, number, require, value
from .operator_envelopes import LEVEL_STAGES, OPERATOR_SYNC_BEATS, stage_controls, stage_levels, synced_seconds


MATRIX_SOURCES = (
    ("KeyDst", "Key"), ("VelDst", "Velocity"), ("MidiCtrl.0", "Pressure"),
    ("MidiCtrl.1", "Bend"), ("MidiCtrl.2", "Wheel"),
)
MODULATION_TARGETS = {str(index): f"Dest{index}" for index in range(1, 20)}
MODULATION_TARGETS.update({"20": "Volume", "21": "Pan", "22": "Tone", "23": "Time"})


def require_modern_operator(device):
    require(device, {"Globals/LegacyMode": "false"})


def envelope_controls(device, read, base, index, minimum, maximum, tempo):
    loop_mode = value(device, base + "LoopMode")
    if loop_mode not in ("0", "1", "2", "3", "4"):
        raise ValueError(f"Operator/{base}LoopMode = {loop_mode}")
    stages = stage_controls(read, base)
    stages.update({stage + "Level": level for stage, level in stage_levels(read, base, minimum, maximum)})
    stages["VelocityTime"] = read(base + "TimeVelScale", -100, 100) / 100
    stages["Mode"] = int(loop_mode)
    if loop_mode in ("2", "3"):
        division = integer(device, base + "RepeatTime", len(OPERATOR_SYNC_BEATS)-1)
        stages["Period"] = synced_seconds(division, tempo)
    if loop_mode == "1":
        stages["Loop"] = read(base + "LoopTime", 0, 60000) / 1000
    return {f"opEnv{label}{index}": setting for label, setting in stages.items()}


def modulation_connection(device, read, base):
    destination = value(device, base + "Connection")
    amount = read(base + "Amount", -100, 100) / 100
    if not amount or destination == "0":
        return None
    label = MODULATION_TARGETS.get(destination)
    if label is None:
        raise ValueError(f"Operator/{base}Connection = {destination} has unsupported modulation")
    return destination, label, amount


def oscillator_switches(device, source, path):
    return {f"op{source}Dest{index}": int(value(device, f"Operator.{index}/{path}") == "true")
            for index in range(4)}


def glide_schedule(device, voices):
    if value(device, "Globals/PortamentoOn") != "true":
        return {}
    seconds = number(device, "Globals/PortamentoTime", 0.1, 10000) / 1000
    if voices != 1:
        return {"poly_glide": seconds}
    return {"mono_schedule": {"glide": seconds, "legato": True}}


def controls(device, tempo=120, automation=()):
    require_modern_operator(device)
    read = partial(number, device)

    result = {
        "opTone": read("Globals/Tone", 0, 1),
        "opInterpolation": int(value(device, "Globals/Interpolation") == "true"),
        "opAntiAlias": int(value(device, "Globals/AntiAlias") == "true"),
        "opEnvTime": read("EnvScale/EnvTime", -100, 100) / 100,
        "opEnvKeyTime": read("EnvScale/EnvTimeKeyScale", -100, 100) / 100,
        "opEnvIncludeAttack": int(value(device, "EnvScale/EnvTimeIncludeAttack") == "true"),
        "opBendRange": read("Globals/PitchBendRange", 0, 24),
        "opTranspose": read("Globals/Transpose", -48, 48),
        "opPan": read("Globals/Panorama", -1, 1),
        "opPanKey": read("Globals/PanoramaKeyScale", 0, 100) / 100,
        "opPanRandom": read("Globals/PanoramaRndScale", 0, 100) / 100,
        "opMatrixNeutralKey": read("MidiCtrl/NeutralKey", 0, 127),
    }
    spread = read("Globals/SpreadAmount", 0, 100) / 100
    if spread:
        result["opSpread"] = spread
    if value(device, "PitchEnv/PitchEnvOn") == "true":
        base = "PitchEnv/PitchEnv/"
        if value(device, "Lfo/LfoOn") == "true":
            result["opPitchLfo"] = int(value(device, "Lfo/LfoPitchEnvOn") == "true")
        destination = integer(device, "PitchEnv/ModDst/Connection", 23)
        amount = read("PitchEnv/ModDst/Amount", -100, 100) / 100
        envelope_amount = read(base + "EnvelopeAmount", -1, 1)
        if destination and amount:
            result["opPitchBTarget"] = destination
            result["opPitchBDepth"] = amount * envelope_amount
        result["opPitchAmount"] = envelope_amount * read("PitchEnv/PitchEnvAmountA", -100, 100) / 100
        result.update(oscillator_switches(device, "Pitch", "PitchEnvOn"))
        result.update(envelope_controls(device, read, base, 0, -48, 48, tempo))
    if value(device, "Lfo/LfoOn") == "true":
        mode = int(read("Lfo/LfoRange", 0, 2))
        wave = int(read("Lfo/LfoType", 0, 6))
        if mode == 2:
            subdivision = int(read("Lfo/LfoRateSynced", 0, len(OPERATOR_SYNC_BEATS)-1))
            rate = tempo / (60 * OPERATOR_SYNC_BEATS[subdivision])
        else:
            raw = read("Lfo/LfoRate", 0, 127)
            rate = 0.020106 if mode == 0 else 8.1757989
            if "opLfoRate" in automation:
                result["opLfoRate"] = raw
            else:
                rate *= 2 ** (raw / 12)
        result.update(envelope_controls(device, read, "Lfo/LfoEnv/", 2, 0, 1, tempo))
        result.update(
            opLfoWave=wave,
            opLfoHz=rate,
            opLfoReset=int(value(device, "Lfo/LfoRetrigger") == "true"),
            opLfoKey=read("Lfo/LfoRateKeyScale", 0, 1),
            opLfoVelocity=read("Lfo/LfoAmountVelScale", -1, 1),
            opLfoDepth=read("Lfo/LfoAmount", 0, 1),
            opLfoPrimary=read("Lfo/LfoAmountA", -100, 100) / 100,
        )
        connection = modulation_connection(device, read, "Lfo/ModDst/")
        if connection:
            target, label, amount = connection
            if target in ("20", "21"):
                result["opLfo" + label] = amount
            else:
                result.update(opLfoSecondaryTarget=int(target), opLfoSecondaryDepth=amount)
        result.update(oscillator_switches(device, "Lfo", "LfoOn"))
        if value(device, "Filter/OnOff") == "true" and value(device, "Filter/LfoOn") == "true":
            result["opLfoFilter"] = 1
    if value(device, "Filter/OnOff") == "true":
        mode = int(read("Filter/Type", 0, 4))
        circuit = int(read(
            "Filter/CircuitLpHp" if mode < 2 else "Filter/CircuitBpNoMo",
            0, 4 if mode < 2 else 1,
        ))
        result.update(
            opFilter=1,
            opFilterMode=mode,
            opFilterCircuit=circuit,
            opFilterDrive=read("Filter/Drive", 0, 24) if circuit and mode < 3 else 0,
            opFilterMorph=read("Filter/Morph", 0, 1) if mode == 4 else 0,
            opFilterSteep=int(value(device, "Filter/Slope") == "true"),
            opCutoff=read("Filter/Frequency", 30, 18500),
            opResonance=read("Filter/Resonance", 0, 1.25),
            opCutoffKey=read("Filter/FrequencyKeyScale", -200, 200) / 100,
            opCutoffVelocity=read("Filter/FrequencyVelScale", -100, 100) / 100,
        )
        shaper = int(read("Shaper/Type", 0, 4))
        if shaper:
            result.update(
                opShaper=shaper,
                opShaperDrive=read("Shaper/Drive", -12, 12),
                opShaperMix=read("Shaper/DryWet", 0, 100) / 100,
            )
        depth = read("Filter/EnvelopeAmount", -100, 100) / 100
        if depth or "opFilterEnv" in automation:
            result.update(envelope_controls(device, read, "Filter/Envelope/", 1, 0, 1, tempo))
            result["opFilterEnv"] = depth
    for source, name in MATRIX_SOURCES:
        for slot in range(2):
            base = f"MidiCtrl/{source}/ModConnections.{slot}/"
            connection = modulation_connection(device, read, base)
            if not connection:
                continue
            _, label, amount = connection
            key = f"opMatrix{name}{label}"
            result[key] = result.get(key, 0) + amount
    return result


def filter_tail_seconds(settings):
    if not settings.get("opFilter"):
        return 0.0

    def matrix_bound(target):
        return sum(abs(settings.get(f"opMatrix{source}Dest{target}", 0))
                   for _, source in MATRIX_SOURCES)

    pitch_depth = abs(settings.get("opPitchBDepth", 0)) * max(
        abs(settings.get(f"opEnv{stage}Level0", 0))
        for stage in LEVEL_STAGES) / 48
    pitch_depth *= 1 + matrix_bound(19)
    pitch_target = settings.get("opPitchBTarget", 0)
    depth = (6*abs(settings["opCutoffKey"]) + 6*abs(settings["opCutoffVelocity"])
             + 9*abs(settings.get("opFilterEnv", 0)) * (1+matrix_bound(15))
             + 4*matrix_bound(10) + 4*pitch_depth*(pitch_target == 10))
    if settings.get("opLfoFilter"):
        amplitude = min(1, abs(settings.get("opLfoDepth", 0)) *
                        (1+abs(settings.get("opLfoVelocity", 0))))
        depth += 4*abs(settings.get("opLfoPrimary", 0))*amplitude**2
    cutoff = max(10, settings["opCutoff"] * 2**-depth)
    r = min(0.9, settings["opResonance"] * (1+matrix_bound(12)))
    q = max(1, (0.5+1.5*r)/(1-r) * 2**(8*pitch_depth*(pitch_target == 12)))
    stages = 1 + bool(settings["opFilterSteep"])
    return stages * 10*q/(math.pi*cutoff)
