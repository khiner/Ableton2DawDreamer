"""Read the supported static Live instrument profiles into editable parameters."""

from functools import partial
from itertools import pairwise
import math
from pathlib import Path
import struct

from .analog import analog
from .tension import tension
from .physical import collision
from .live_xml import SYNC_BEATS, flag, integer, number, require, value
from .operator_envelopes import LEVEL_STAGES, OPERATOR_SYNC_BEATS, SILENT_LEVEL, stage_controls, synced_seconds
from .operator_global import require_modern_operator
from .operator_oscillators import operator_polyphony, parse_operator_fm
from .sample_assets import sample_file
from . import sampler

from .sfizz_live import parse_sfizz


def single_sine_operator(d):
    # The FM reader requires fields this profile never used and drops quiet carriers.
    # Keep eligibility based on the saved settings of the single-sine path.
    for i in range(1, 4):
        if value(d, f"Operator.{i}/IsOn") == "true" and number(d, f"Operator.{i}/Volume") > SILENT_LEVEL:
            raise ValueError(f"Operator oscillator {'ABCD'[i]} is active")
    require(
        d,
        {
            "Filter/OnOff": "false",
            "Lfo/LfoOn": "false",
            "PitchEnv/PitchEnvOn": "false",
            "Globals/PortamentoOn": "false",
            "Globals/Transpose": 0,
            "Globals/AntiAlias": "false",
            "Globals/Interpolation": "true",
            "Globals/SpreadAmount": 0,
            "Globals/Panorama": 0,
            "Globals/PanoramaKeyScale": 0,
            "Globals/PanoramaRndScale": 0,
            "EnvScale/EnvTime": 0,
            "EnvScale/EnvTimeKeyScale": 0,
        },
    )
    osc = d.find("Operator.0")
    if osc is None:
        raise ValueError("missing Operator/Operator.0")
    require(
        osc,
        {
            "IsOn": "true",
            "Retrigger": "true",
            "Phase": 0,
            "WaveForm": 0,
            "Feedback": 0,
            "KeyScale": 0,
            "Tune/FixedFrequencyOn": "false",
            "Tune/Coarse": 1,
            "Tune/Fine": 0,
            "Tune/VelCoarseScale": 0,
            "Envelope/TimeVelScale": 0,
            "Envelope/LoopMode": 0,
            "Envelope/DecayLevel": 1,
            "Envelope/AttackSlope": 0,
            "Envelope/DecaySlope": 1,
            "Envelope/ReleaseSlope": 1,
        },
    )
    for path in ("Envelope/AttackLevel", "Envelope/ReleaseLevel"):
        number(osc, path, 0, SILENT_LEVEL)
    require(d, {f"MidiCtrl/{source}/ModConnections.{slot}/Amount": 0
                for source in ("KeyDst", "VelDst") for slot in range(2)})
    env = osc.find("Envelope")
    controls = stage_controls(partial(number, env), "", label=str.lower, shape=())
    controls.update(
        sustain=number(env, "SustainLevel", 0, 1),
        sensitivity=number(osc, "VelScale", 0, 100) / 100,
        level=number(osc, "Volume", 0) * number(d, "Globals/Volume", 0),
    )
    return dict(kind="operator", controls=controls, **operator_polyphony(d))


def operator(d, tempo=120):
    require_modern_operator(d)
    try:
        return single_sine_operator(d)
    except ValueError:
        return parse_operator_fm(d, tempo)


def drift_clock(device, prefix, tempo):
    mode = integer(device, prefix + "_Mode", 3)
    if mode == 0:
        return number(device, prefix + "_Rate", .1699, 1700), 0
    if mode == 1:
        return 1 / number(device, prefix + "_Time", .0999, 60), 0
    if mode == 2:
        return number(device, prefix + "_Ratio", .2499, 16), 1
    division = integer(device, prefix + "_SyncedRate", len(SYNC_BEATS) - 1)
    return tempo / (60*SYNC_BEATS[division]), 0


def drift_envelope(device, index, prefix=""):
    return {prefix + stage if prefix else stage.lower():
            number(device, f"Envelope{index}_{stage}", 0, 1 if stage == "Sustain" else 60)
            for stage in LEVEL_STAGES}


def drift_fields(d):
    fields = dict(Filter_Frequency="cutoff", Filter_Resonance="resonance", Filter_Tracking="tracking",
                  Filter_HiPassFrequency="highpass", Global_DriftDepth="driftDepth", Global_VolVelMod="sensitivity",
                  Oscillator1_Shape="shape", Oscillator1_ShapeMod="shapeMod", Global_Volume="master",
                  Global_Transpose="transpose", Lfo_Amount="lfoAmount", Lfo_ModAmount="lfoAmountMod",
                  CyclingEnvelope_MidPoint="cycleTilt", CyclingEnvelope_Hold="cycleHold")
    for path, label in (("Lfo", "lfoRate"), ("CyclingEnvelope", "cycleRate")):
        mode = value(d, path+"_Mode", "")
        if mode in ("0", "2"):
            fields[path+("_Rate" if mode == "0" else "_Ratio")] = label
    for i in (1, 2):
        fields[f"Filter_ModAmount{i}"] = f"cutoffMod{i}"
        fields[f"PitchModulation_Amount{i}"] = f"pitchMod{i}"
        for stage in LEVEL_STAGES:
            fields[f"Envelope{i}_{stage}"] = stage.lower() if i == 1 else "mod"+stage
        if value(d, f"Mixer_OscillatorOn{i}") == "true":
            fields[f"Mixer_OscillatorGain{i}"] = "level" if i == 1 else "level2"
    if value(d, "Mixer_NoiseOn") == "true":
        fields["Mixer_NoiseLevel"] = "noiseLevel"
    for i in (1, 2, 3):
        if value(d, f"ModulationMatrix_Target{i}", "0") != "0":
            fields[f"ModulationMatrix_Amount{i}"] = f"matrixAmount{i}"
    return fields


def drift(d, tempo=120, automation=()):
    poly_depth = number(d, "Global_PolyVoiceDepth", 0, 1)
    highpass = number(d, "Filter_HiPassFrequency", 9.99, 20480)
    wave = integer(d, "Oscillator1_Type", 6)
    controls = drift_envelope(d, 1)
    transpose = number(d, "Global_Transpose", -48, 48)
    volume = number(d, "Global_Volume", 0)
    if {"level", "level2", "noiseLevel", "master"} & set(automation):
        controls["master"], volume = volume, 1
    if "transpose" in automation:
        controls["transpose"], transpose = transpose, 0
    controls.update(
        triangle=int(wave == 1),
        tune=12 * number(d, "Oscillator1_Transpose", -2, 3) + transpose,
        cutoff=number(d, "Filter_Frequency", 20, 20000),
        resonance=number(d, "Filter_Resonance", 0, 0.7),
        sensitivity=number(d, "Global_VolVelMod", 0, 1),
        level=volume * number(d, "Mixer_OscillatorGain1", 0),
    )
    shape = number(d, "Oscillator1_Shape", 0, 1)
    wave_controls = dict(wave1=wave, shape=shape)
    if shape or wave not in (1, 4) or "shape" in automation:
        controls.update(wave_controls)
    if integer(d, "Filter_Type", 1):
        controls["filterTypeII"] = 1
    if highpass > 10.01:
        controls["highpass"] = highpass
    depth = number(d, "Global_DriftDepth", 0, 1)
    if depth:
        controls["driftDepth"] = depth
    modulation_sources = set()
    for prefix, path in (("cutoff", "Filter_Mod"), ("pitch", "PitchModulation_")):
        for slot in (1, 2):
            amount = number(d, f"{path}Amount{slot}", -1, 1)
            if amount or f"{prefix}Mod{slot}" in automation:
                source = integer(d, f"{path}Source{slot}", 6)
                controls.update({f"{prefix}Mod{slot}": amount, f"{prefix}Source{slot}": source})
                modulation_sources.add(source)
    for slot in (1, 2, 3):
        amount = number(d, f"ModulationMatrix_Amount{slot}", -1, 1)
        if not amount and f"matrixAmount{slot}" not in automation:
            continue
        target = integer(d, f"ModulationMatrix_Target{slot}", 11)
        if target == 0:
            continue
        source = integer(d, f"ModulationMatrix_Source{slot}", 6)
        # The saved destination menu starts with None.
        target -= 1
        if (target == 8 and source == 2) or (target == 9 and source in (1, 2)):
            raise ValueError(f"Drift/ModulationMatrix_Target{slot} requires a non-feedback clock modulation route")
        controls.update({
            f"matrixAmount{slot}": amount,
            f"matrixSource{slot}": source,
            f"matrixTarget{slot}": target,
        })
        modulation_sources.add(source)
        if target == 1:
            controls.update(wave_controls)
        if target in (8, 9):
            modulation_sources.add(2 if target == 8 else 1)
    routed_modulation = bool(modulation_sources)
    shape_mod = number(d, "Oscillator1_ShapeMod", -1, 1)
    if shape_mod or "shapeMod" in automation:
        shape_source = integer(d, "Oscillator1_ShapeModSource", 6)
        controls.update(wave_controls, shapeMod=shape_mod, shapeSource=shape_source)
        modulation_sources.add(shape_source)
    if 2 in modulation_sources:
        lfo_rate, ratio = drift_clock(d, "Lfo", tempo)
        lfo_shape = integer(d, "Lfo_Shape", 8)
        amount_mod = number(d, "Lfo_ModAmount", -1, 1)
        if amount_mod or "lfoAmountMod" in automation:
            source = integer(d, "Lfo_ModSource", 7)
            controls.update(lfoAmountMod=amount_mod, lfoAmountSource=source)
            modulation_sources.add(source)
        controls.update(lfoShape=lfo_shape, lfoRate=lfo_rate, lfoRatio=ratio,
                        lfoAmount=number(d, "Lfo_Amount", 0, 1),
                        lfoReset=flag(d, "Lfo_Retrigger"))
    if 1 in modulation_sources:
        envelope_mode = integer(d, "Global_Envelope2Mode", 1)
        if envelope_mode == 0:
            controls.update(drift_envelope(d, 2, "mod"))
        else:
            rate, ratio = drift_clock(d, "CyclingEnvelope", tempo)
            controls.update(cycleEnabled=1, cycleRate=rate, cycleRatio=ratio,
                            cycleTilt=number(d, "CyclingEnvelope_MidPoint", 0, 1),
                            cycleHold=number(d, "CyclingEnvelope_Hold", 0, 1))
    tracking = number(d, "Filter_Tracking", 0, 1)
    if tracking:
        controls["tracking"] = tracking
    if not flag(d, "Mixer_OscillatorOn1"):
        controls["level"] = 0
    if not flag(d, "Filter_OscillatorThrough1"):
        controls["bypass1"] = 1
    if flag(d, "Mixer_OscillatorOn2"):
        controls.update(
            wave2=integer(d, "Oscillator2_Type", 4),
            bypass2=1 - flag(d, "Filter_OscillatorThrough2"),
            tune2=12 * number(d, "Oscillator2_Transpose", -2, 3) + transpose
            + number(d, "Oscillator2_Detune", -12, 12),
            level2=volume * number(d, "Mixer_OscillatorGain2", 0),
        )
    if flag(d, "Mixer_NoiseOn"):
        controls["noiseLevel"] = volume * number(d, "Mixer_NoiseLevel", 0)
        controls["bypassNoise"] = 1 - flag(d, "Filter_NoiseThrough")
    voices = (4, 8, 16, 24, 32)[int(number(d, "Global_VoiceCount", 0, 4))]
    expanded_controls = ("highpass", "filterTypeII", "tracking", "wave1", "level2", "noiseLevel",
                         "driftDepth")
    # The original saw and triangle profiles use the reset model qualified on
    # their summed chord releases. Expanded patches track the saved switch.
    baseline = not routed_modulation and not any(controls.get(key) for key in expanded_controls)
    reset = 1 if baseline else flag(d, "Global_ResetOscillatorPhase")
    controls["polyPhaseReset"] = reset
    device = dict(kind="drift", voices=voices, controls=controls)
    if poly_depth:
        device["poly_voice_depth"] = poly_depth
    if controller_sources := sorted(modulation_sources & {5, 6}):
        device["controller_sources"] = controller_sources
    if mode := integer(d, "Global_VoiceMode", 3):
        name, count = (("mono", 1), ("stereo", voices // 2), ("unison", voices // 4))[mode - 1]
        device.update(drift_voice_mode=name, voices=count)
        controls["voiceDepth"] = number(d, f"Global_{name.title()}VoiceDepth", 0, 1)
        if baseline:
            reset = flag(d, "Global_ResetOscillatorPhase")
        controls["monoPhaseReset" if name == "mono" else "stackPhaseReset"] = reset
        if name == "mono":
            legato = bool(flag(d, "Global_Legato"))
            device["mono_schedule"] = dict(
                legato=legato,
                glide=0.445 * number(d, "Global_Glide", 0, 2) if legato else 0,
                glide_curve=.5,
                linear_hz=True,
                phase_reset=bool(reset),
            )
    return device


def simpler_snap_end(sample, frames, begin, end):
    """Resolve the saved stop flag against Live 12's sample analysis markers."""
    analysis = Path(sample + ".asd")
    if not analysis.is_file():
        raise ValueError(f"Simpler/Player/Snap = true requires {analysis.name} beside {Path(sample).name}")
    with analysis.open("rb") as stream:
        header = stream.read(6)
        if len(header) != 6 or header[:2] != b"\x06I":
            raise ValueError(f"unrecognized Live sample analysis header: {analysis.name}")
        count = struct.unpack_from("<I", header, 2)[0]
        if not 2 <= count <= frames + 1 or analysis.stat().st_size < 6 + 4 * count:
            raise ValueError(f"invalid sample analysis marker count: {analysis.name}")
        table = stream.read(4 * count)
    # The boundary sentinels delimit the file. Live leaves a short region
    # alone if it contains fewer than two interior markers. The start flag
    # stays at its saved frame even when it falls between markers.
    previous = -1
    inside = 0
    snapped = end
    for index, (frame,) in enumerate(struct.iter_unpack("<I", table)):
        if frame <= previous or (index == 0 and frame != 0) or frame > frames:
            raise ValueError(f"invalid sample analysis marker {frame} in {analysis.name}")
        if begin < frame <= end and frame < frames:
            inside += 1
            snapped = frame
        previous = frame
    if previous != frames:
        raise ValueError(f"{analysis.name} ends at frame {previous}; WAV has {frames} frames")
    return snapped if inside >= 2 else end


def simpler_fields(d):
    mode = value(d, "Globals/PlaybackMode")
    fields = {"VolumeAndPan/Volume": "volume_db", "VolumeAndPan/Panorama": "simplerPan",
              "VolumeAndPan/VolumeVelScale": "sensitivity", "VolumeAndPan/PanoramaKeyScale": "simplerKeyPan"}
    if mode == "0":
        base = "VolumeAndPan/Envelope/"
        fields[base+"SustainLevel"] = "sustain"
        fields["Player/LoopModulators/LoopFade"] = "loopFade"
        for stage in ("Attack", "Decay", "Release"):
            fields[base+stage+"Time"] = stage.lower()
            fields[base+stage+"Slope"] = stage.lower()+"Slope"
    elif mode == "1":
        for edge in ("In", "Out"):
            fields[f"VolumeAndPan/OneShotEnvelope/Fade{edge}Time"] = f"fade{edge}"
    base = "Filter/Slot/Value/SimplerFilter/"
    if value(d, "Filter/IsOn") == "true":
        fields.update({base+path: key for path, key in dict(Freq="filterHz", Res="filterRes",
                       ModByPitch="filterKeyTracking", ModByVelocity="filterVelocity", X="filterMorph").items()})
        if value(d, base+"Envelope/IsOn", "false") == "true" and mode != "2":
            fields[base+"Envelope/Amount"] = "filterAmount"
            fields[base+"Envelope/SustainLevel"] = "filterHold"
            for stage in ("Attack", "Decay", "Release"):
                fields[base+"Envelope/"+stage+"Time"] = "filter"+stage
    if value(d, "Lfo/IsOn") == "true" and mode != "2":
        fields.update({"Pitch/PitchLfoAmount": "lfoPitch", "VolumeAndPan/VolumeLfoAmount": "lfoVolume",
                       "VolumeAndPan/PanoramaLfoAmount": "lfoPan", base+"ModByLfo": "lfoFilter"})
        for field, key in dict(Frequency="lfoRate", Offset="lfoOffset", FrequencyKeyScale="lfoKey", Attack="lfoAttack").items():
            fields["Lfo/Slot/Value/SimplerLfo/"+field] = key
    return fields


def simpler(d, set_path, tempo=120, automation=()):
    multi = d.tag == "MultiSampler"
    selector = number(d, "Player/SampleSelector", 0, 127)
    sample_map = d.find("Player/MultiSampleMap")
    if sample_map is None:
        raise ValueError(("Sampler" if multi else "Simpler") + " requires a sample map")
    power = value(sample_map, "LayerCrossfade", "0") == "1"
    active = []
    for part in sample_map.findall("SampleParts/*"):
        low = number(part, "SelectorRange/Min", 0, 127)
        high = number(part, "SelectorRange/Max", 0, 127) if multi or low <= selector else None
        if flag(part, "IsActive") and high is not None and (multi or selector <= high):
            active.append((part, low, high))
    active = [entry for entry in active if value(entry[0], "Solo", "false") == "true"] or active
    if not active:
        raise ValueError(("Sampler" if multi else "Simpler") + " requires an active sample part")
    if multi:
        patch = sampler.sampler(d, tempo, automation)
        shared, playback = None, {}
    else:
        shared, playback = simpler_settings(d, tempo, automation)
    layers = []
    for part, selector_low, selector_high in active:
        layer = sample_layer(part, set_path, tempo, shared, **playback)
        if multi:
            sampler.loops(part, layer)
            layer["kind"] = "sampler"
            layer["scale"] = number(part, "TuneScale", -200, 200) / 100
            layer["level"] = number(part, "Volume", 0)
        else:
            controls = layer["controls"]
            controls["level"] *= number(part, "Volume", 0)
        for path, key, prefix, lowest in (("KeyRange", "keys", "layerKey", 0),
                                          ("VelocityRange", "velocities", "layerVelocity", 1),
                                          ("SelectorRange", None, None, 0)):
            if key is None:
                low, high = selector_low, selector_high
            else:
                low = number(part, path + "/Min", lowest, 127)
                high = number(part, path + "/Max", low, 127)
            fade_in = number(part, path + "/CrossfadeMin", low, high)
            fade_out = number(part, path + "/CrossfadeMax", fade_in, high)
            if multi:
                if (low, fade_in, fade_out, high) != (lowest, lowest, 127, 127):
                    layer[key or "selector"] = [low, fade_in, fade_out, high]
                continue
            if key and (low, high) != (lowest, 127):
                layer[key] = [int(low), int(high)]
            if (fade_in, fade_out) == (low, high):
                continue
            if prefix:
                controls.update({prefix + "Low": low, prefix + "High": high,
                                 prefix + "FadeIn": fade_in - low, prefix + "FadeOut": high - fade_out})
                if power:
                    controls["layerPower"] = 1
            else:
                controls["level"] *= min(1, (selector - low) / max(1, fade_in - low) if fade_in > low else 1,
                                         (high - selector) / max(1, high - fade_out) if fade_out < high else 1)
        pan = number(part, "Panorama", -1, 1)
        if pan:
            layer["pan"] = pan
        layers.append(layer)
    if multi:
        patch["sample_layers"] = layers
        return patch
    if len(layers) == 1 and not any(k in layers[0] for k in ("keys", "velocities", "pan")):
        return layers[0]
    if any("slices" in layer or "mono_schedule" in layer for layer in layers):
        raise ValueError("Simpler sample layers require Classic or One-Shot without mono portamento")
    if value(sample_map, "RoundRobin", "false") == "true":
        require(sample_map, {"RoundRobinResetPeriod": 0})
        mode = integer(sample_map, "RoundRobinMode", 3)
        if mode not in (0, 3):
            raise ValueError("Simpler round robin requires Forward or Random")
        # Live advances the cycle independently within each velocity zone.
        cycles = {}
        for layer in layers:
            zone = (*layer.get("keys", (0, 127)), *layer.get("velocities", (1, 127)))
            cycles.setdefault(zone, []).append(layer)
        for zone, cycle in cycles.items():
            for index, layer in enumerate(cycle):
                layer["round_robin"] = [index, len(cycle)]
                if mode == 3:
                    layer["random_seed"] = f"{value(sample_map, 'RoundRobinRandomSeed', '0')}:{zone}"
    return {"kind": "simpler", "sample_layers": layers}


def simpler_envelope_controls(node, prefix, tempo):
    mode = integer(node, "LoopMode", 4)
    velocity_time = number(node, "TimeVelScale", -100, 100)
    controls = {}
    if velocity_time:
        controls[prefix + "VelocityTime"] = velocity_time / 100
    if mode:
        controls[prefix + "Mode"] = mode
        if mode == 1:
            controls[prefix + "LoopTime"] = number(node, "LoopTime", 0, 20000) / 1000
        elif mode in (2, 3):
            division = integer(node, "RepeatTime", len(OPERATOR_SYNC_BEATS) - 1)
            controls[prefix + "Period"] = synced_seconds(division, tempo)
    return controls


def simpler_settings(d, tempo, automation=()):
    require(
        d,
        {
            "Player/SubOsc/IsOn": "false",
            "Shaper/IsOn": "false",
            "VolumeAndPan/PanoramaRnd": 0,
            "VolumeAndPan/VolumeKeyScale": 0,
            "Globals/SpreadAmount": 0,
            "Globals/KeyZoneShift": 0,
        },
    )
    mode = integer(d, "Globals/PlaybackMode", 2)
    slice_playback = integer(d, "SimplerSlicing/PlaybackMode", 2) if mode == 2 else None
    controls = dict(level=10 ** (number(d, "VolumeAndPan/Volume", -120, 36) / 20),
                    sensitivity=number(d, "VolumeAndPan/VolumeVelScale", 0, 1))
    if "volume_db" in automation:
        controls["level"] = 1  # Layer gain remains independent of the device fader.
    fine = number(d, "Pitch/TransposeFine", -50, 50)
    device = dict(kind="simpler", voices=1, controls=controls,
                  transpose=number(d, "Pitch/TransposeKey", -48, 48) + fine / 100)
    if flag(d, "Player/Reverse"):
        device["reverse"] = True
    for label, path in (("simplerPan", "Panorama"), ("simplerKeyPan", "PanoramaKeyScale")):
        amount = number(d, "VolumeAndPan/" + path, -1, 1)
        if amount:
            controls[label] = amount
    playback = dict(snap=flag(d, "Player/Snap"), classic=None, slice_playback=slice_playback)
    if mode == 0:
        loop = "Player/LoopModulators/"
        envelope = "VolumeAndPan/Envelope/"
        controls.update(simpler_envelope_controls(d.find(envelope.rstrip("/")), "ampEnv", tempo))
        if controls.get("ampEnvVelocityTime") and flag(d, "Globals/RetriggerMode"):
            device["sample_retrigger"] = True
        looping = flag(d, loop + "LoopOn")
        playback["classic"] = (number(d, loop + "SampleStart", 0, 1),
                               number(d, loop + "SampleLength", 0, 1),
                               number(d, loop + "LoopLength", 0, 1), looping)
        controls.update(
            classic=1,
            loopFade=number(d, loop + "LoopFade", 0, 1) if looping else 0,
            equalPower=flag(d, "Player/UseConstPowCrossfade"),
            sustain=number(d, envelope + "SustainLevel", 0, 1),
        )
        controls.update(stage_controls(partial(number, d), envelope, label=str.lower))
    elif mode == 1:
        env = "VolumeAndPan/OneShotEnvelope/"
        gate = number(d, env + "SustainMode", 0, 1) == 1
        controls.update(fadeIn=number(d, env + "FadeInTime", 0, 60000) / 1000,
                        fadeOut=number(d, env + "FadeOutTime", 0, 60000) / 1000)
        if gate:
            device["sample_dsp"] = "sample_gate"
            controls["release"] = max(0.001, controls["fadeOut"])
    if mode == 0 or slice_playback == 1:
        device.update(sample_dsp="sample_gate", voices=int(number(d, "Globals/NumVoices", 1, 32)))
    gated = "sample_dsp" in device
    if flag(d, "Pitch/Envelope/IsOn"):
        pitch_env = d.find("Pitch/Envelope/Slot/Value/SimplerPitchEnvelope")
        if amount := number(pitch_env, "Amount", -48, 48):
            if not gated or mode == 2:
                raise ValueError("Simpler pitch envelope requires Classic or One-Shot Gate")
            controls.update(pitchAmount=amount, **simpler_envelope_controls(pitch_env, "pitchEnv", tempo))
            controls.update(stage_controls(partial(number, pitch_env), "", label="pitch{}".format,
                                           shape=(("Level", "Level"), ("Slope", "Slope"))))
            controls["pitchSustain"] = number(pitch_env, "SustainLevel", -1, 1)
    portamento = number(d, "Globals/PortamentoMode")
    if portamento:
        if portamento not in (1, 2) or mode != 0 or device["voices"] != 1:
            raise ValueError("Simpler/Globals/PortamentoMode requires one Classic voice")
        device["mono_schedule"] = dict(glide=.922 * number(d, "Globals/PortamentoTime", 0, 60000) / 1000,
                                       legato=portamento == 2, poly_glide=portamento == 1)
    if flag(d, "Filter/IsOn"):
        filter_node = d.find("Filter/Slot/Value/SimplerFilter")
        require(filter_node, {"CircuitLpHp": 0, "CircuitBpNoMo": 0, "Drive": 0})
        filter_type = integer(filter_node, "Type", 4)
        controls.update(
            simpleFilter=filter_type+1,
            simpleSlope=flag(filter_node, "Slope"),
            filterHz=number(filter_node, "Freq", 10, 24000),
            filterRes=number(filter_node, "Res", 0, 1.25),
            filterKeyTracking=number(filter_node, "ModByPitch", 0, 1),
            filterVelocity=number(filter_node, "ModByVelocity", 0, 1),
            filterMorph=number(filter_node, "X", 0, 1) if filter_type == 4 else 0,
        )
        filter_env = filter_node.find("Envelope")
        if flag(filter_env, "IsOn") and ((amount := number(filter_env, "Amount", -72, 72)) or "filterAmount" in automation):
            if not gated:
                raise ValueError("Simpler/Filter/Envelope/Amount requires Classic or One-Shot Gate")
            controls.update(
                simpler_envelope_controls(filter_env, "filterEnv", tempo),
                filterAmount=amount,
                filterHold=number(filter_env, "SustainLevel", 0, 1),
                **stage_controls(partial(number, filter_env), "", label="filter{}".format, shape=()),
            )
    if flag(d, "Lfo/IsOn"):
        lfo = d.find("Lfo/Slot/Value/SimplerLfo")
        modulation = dict(
            lfoPitch=number(d, "Pitch/PitchLfoAmount", 0, 1),
            lfoVolume=number(d, "VolumeAndPan/VolumeLfoAmount", 0, 1),
            lfoPan=number(d, "VolumeAndPan/PanoramaLfoAmount", 0, 1),
        )
        if controls.get("simpleFilter"):
            modulation["lfoFilter"] = number(filter_node, "ModByLfo", 0, 24)
        if any(modulation.values()) or modulation.keys() & set(automation):
            if not gated:
                raise ValueError("Simpler/Lfo requires Classic or One-Shot Gate")
            require(lfo, {"RateType": 0, "StereoMode": 0, "Phase": 0})
            shape = integer(lfo, "Type", 5)
            controls.update(
                modulation,
                lfoShape=shape,
                lfoOffset=number(lfo, "Offset", 0, 360),
                lfoKey=number(lfo, "FrequencyKeyScale", 0, 1),
                lfoRate=number(lfo, "Frequency", 0.001, 1000),
                lfoAttack=number(lfo, "Attack", 0, 60000) / 1000,
                lfoReset=flag(lfo, "Retrigger"),
            )
    return device, playback


def sample_layer(part, set_path, tempo, shared, *, snap=False, classic=None, slice_playback=None):
    multi = shared is None
    if not multi:
        require(part, {"TuneScale": 100})
    sample, info = sample_file(part.find("SampleRef/FileRef"), set_path, aiff=multi)
    begin = int(number(part, "SampleStart", 0, info.frames - 1))
    # Live accepts either a last-frame index or the frame count at EOF.
    end = min(info.frames, int(number(part, "SampleEnd", begin, info.frames)) + 1)
    if snap:
        end = simpler_snap_end(sample, info.frames, begin, end)
    layer = dict(sample=sample, start=begin, end=end,
                 root_key=number(part, "RootKey", 0, 127),
                 transpose=number(part, "Detune", -100, 100) / 100)
    warp = part.find("SampleWarpProperties")
    if multi:
        if warp is not None and flag(warp, "IsWarped"):
            raise ValueError("Sampler does not support warped samples")
        return layer
    controls = shared["controls"].copy()
    layer = dict(shared, **layer, controls=controls)
    layer["transpose"] += shared["transpose"]
    reverse = shared.get("reverse", False)
    if flag(warp, "IsWarped"):
        if reverse:
            raise ValueError("Simpler Warp with Player/Reverse requires a Live-resaved Reverse Sample asset")
        if number(warp, "WarpMode") != 3:
            raise ValueError("Simpler Warp requires Re-Pitch mode")
        markers = [(float(m.get("SecTime", "nan")), float(m.get("BeatTime", "nan")))
                   for m in warp.findall("WarpMarkers/WarpMarker")]
        if (len(markers) < 2 or any(not math.isfinite(point) for marker in markers for point in marker)
                or any(a >= b or x >= y for (a, x), (b, y) in pairwise(markers))):
            raise ValueError("Simpler Re-Pitch requires increasing sample-time and beat markers")
        if len(markers) == 2:
            (a, x), (b, y) = markers
            layer["warp_speed"] = (b - a) * tempo / ((y - x) * 60)
        else:
            layer["warp_map"] = [[seconds, beat * 60 / tempo] for seconds, beat in markers]
            layer["warp_grid_seconds"] = 60 / (8 * tempo)
    if classic:
        start, length, loop, looping = classic
        region = end - begin
        layer_start = begin + round(region * start)
        layer_end = min(end, layer_start + round(region * length))
        if layer_end <= layer_start:
            raise ValueError("Simpler Classic playback region is empty")
        loop_frames = round((layer_end - layer_start) * loop) if looping else 0
        if looping and loop_frames < 1:
            raise ValueError("Simpler Classic loop region is empty")
        if "warp_map" in layer:
            # The playback controls divide the warped beat span.
            layer["warp_classic"] = [start, length, loop if looping else 0]
        elif reverse:
            # Reverse starts at the sample end. The wrap returns to the
            # reverse-side edge of the forward playback region.
            layer.update(start=layer_end - loop_frames if looping else layer_start, end=end)
        else:
            layer.update(start=layer_start, end=layer_end)
        controls["loopFrames"] = loop_frames
    elif slice_playback is not None:
        marker_paths = ("SlicePoints", "BeatSlicePoints", "RegionSlicePoints", "ManualSlicePoints")
        style = integer(part, "SlicingStyle", len(marker_paths) - 1)
        points = {begin, end}
        for marker in part.findall(marker_paths[style] + "/SlicePoint"):
            seconds = float(marker.get("TimeInSeconds", "nan"))
            if not math.isfinite(seconds):
                raise ValueError("Simpler has an invalid saved slice marker")
            frame = round(seconds * info.samplerate)
            if begin < frame < end:
                points.add(frame)
        if not 3 <= len(points) <= 65:
            raise ValueError("Simpler Slice requires 2 to 64 slices with saved boundaries")
        layer.update(root_key=36, slices=sorted(points))
        controls["sliceCount"] = len(points) - 1
        if slice_playback == 2:
            layer["slice_through"] = True
    return layer


DRUM_PLAYBACK_EFFECTS = (
    (("StretchFactor", 1, 20), ("StretchGrainSize", .00499, .301)),
    (("LoopOffset", 0, 1), ("LoopLength", .00999, .5)),
    (("PitchEnvelopeAmount", -1, 1), ("PitchEnvelopeDecay", .00499, 2)),
    (("PunchAmount", 0, 1), ("PunchTime", .05999, 1)),
    (("EightBitResamplingRate", 999.9, 30001), ("EightBitFilterDecay", .00999, 5.001)),
    (("FmAmount", 0, 1), ("FmFrequency", 9.999, 4501)),
    (("RingModAmount", 0, 1), ("RingModFrequency", 1, 5000)),
    (("SubOscAmount", 0, 1), ("SubOscFrequency", 29.999, 120)),
    (("NoiseAmount", 0, 1), ("NoiseFrequency", 180, 15000)),
)


def drum_fields(d):
    fields = dict(Volume="volume_db", Voice_Gain="level", Pan="drumPan", Voice_VelocityToVolume="sensitivity",
                  Voice_Envelope_Attack="attack", Voice_Envelope_Hold="hold", Voice_Envelope_Decay="decay",
                  Voice_ModulationAmount="drumModAmount")
    if value(d, "Voice_Filter_On") == "true":
        fields.update(Voice_Filter_Frequency="filterHz", Voice_Filter_Resonance="filterRes",
                      Voice_Filter_PeakGain="filterGain")
    if value(d, "Effect_On") == "true":
        amount, parameter = DRUM_PLAYBACK_EFFECTS[integer(d, "Effect_Type", len(DRUM_PLAYBACK_EFFECTS)-1)]
        fields["Effect_"+amount[0]] = "drumEffectAmount"
        fields["Effect_"+parameter[0]] = "drumEffectParameter"
    return fields


def drum(d, set_path, automation=()):
    envelope_mode = integer(d, "Voice_Envelope_Mode", 1)
    detune = number(d, "Voice_Detune", -.5, .5)
    pan = number(d, "Pan", -1, 1)
    sample, info = sample_file(d.find("UserSample/Value/SampleRef/FileRef"), set_path)
    frames = info.frames
    begin = round(frames * number(d, "Voice_PlaybackStart", 0, 1))
    end = min(frames, begin + round(frames * number(d, "Voice_PlaybackLength", 0, 1)))
    if begin >= end:
        raise ValueError("Drum Sampler playback region is empty")
    controls = {p: number(d, "Voice_Envelope_" + p.title(), 0, 120) for p in ("attack", "hold", "decay")}
    controls.update(
        level=number(d, "Voice_Gain", 0) * 10 ** (number(d, "Volume", -120, 36) / 20),
        sensitivity=number(d, "Voice_VelocityToVolume", 0, 1),
    )
    if "volume_db" in automation or "level" in automation:
        controls.update(level=number(d, "Voice_Gain", 0), volume_db=number(d, "Volume", -120, 36))
    if envelope_mode:
        controls["drumGate"] = 1
    if pan:
        controls["drumPan"] = pan
    if flag(d, "Voice_PitchToEnvelopeModulation"):
        controls["pitchEnvelope"] = 1
    if flag(d, "Voice_Filter_On"):
        filter_type = integer(d, "Voice_Filter_Type", 3)
        controls.update(
            filterMode=filter_type + 1,
            filterHz=number(d, "Voice_Filter_Frequency", 10, 24000),
            filterRes=number(d, "Voice_Filter_Resonance", 0, 1),
            filterGain=number(d, "Voice_Filter_PeakGain", 0.001, 100),
        )
    modulation = number(d, "Voice_ModulationAmount", -1, 1)
    if modulation or "drumModAmount" in automation:
        require(d, {"Voice_ModulationSource": 0})
        target = integer(d, "Voice_ModulationTarget", 5)
        controls.update(drumModAmount=modulation, drumModTarget=target)
    if flag(d, "Effect_On"):
        mode = integer(d, "Effect_Type", len(DRUM_PLAYBACK_EFFECTS) - 1)
        (amount_path, amount_min, amount_max), (param_path, param_min, param_max) = DRUM_PLAYBACK_EFFECTS[mode]
        controls.update(
            drumEffect=mode + 1,
            drumEffectAmount=number(d, "Effect_" + amount_path, amount_min, amount_max),
            drumEffectParameter=number(d, "Effect_" + param_path, param_min, param_max),
        )
    return dict(
        kind="drum_sampler",
        voices=1,
        sample=sample,
        start=begin,
        end=end,
        root_key=60,
        transpose=number(d, "Voice_Transpose", -48, 48) + detune,
        controls=controls,
    )


ELECTRIC_KNOBS = {name: name[0].lower() + name[1:] for name in """
    Volume KeyboardFineTune KeyboardStretch MalletStiffness MalletStiffnessKeyboard
    MalletStiffnessVelocity MalletForceStrength MalletForceKeyboard MalletForceVelocity
    MalletNoisePitch MalletNoiseDecay MalletNoiseAmount MalletNoiseKeyboardScaling
    ForkReleaseTime ForkTineDecay ForkTineVolume ForkTineKeyboardScaling ForkTineColor
    ForkToneBarDecay ForkToneBarVolume PickupSymmetry PickupDistance PickupAmpIn
    PickupAmpOut PickupAmpKeyboardScaling DamperTone DamperAmount DamperBalance
""".split()}


def electric(dev):
    controls = {key: number(dev, name, 0, 1) for name, key in ELECTRIC_KNOBS.items()}
    controls.update(transpose=integer(dev, "KeyboardTranspose", 24) - 12,
                    pickupModel=integer(dev, "PickupModel", 1),
                    bendRange=12 * number(dev, "PitchBendRange", 0, 1))
    return dict(kind="electric", voices=2 + integer(dev, "Polyphony", 30), controls=controls)


def parse_instrument(dev, set_path, tempo, *, asset_root=None, automation=()):
    if dev.tag == "StringStudio":
        return tension(dev, tempo)
    if dev.tag == "LoungeLizard":
        return electric(dev)
    if dev.tag == "Collision":
        return collision(dev, tempo)
    if dev.tag == "UltraAnalog":
        return analog(dev, tempo)
    if dev.tag == "Operator":
        return operator(dev, tempo)
    if dev.tag == "Drift":
        return drift(dev, tempo, automation)
    if dev.tag in ("OriginalSimpler", "MultiSampler"):
        return simpler(dev, set_path, tempo, automation)
    if dev.tag == "DrumCell":
        return drum(dev, set_path, automation)
    if dev.tag == "PluginDevice":
        return parse_sfizz(dev, set_path, asset_root=asset_root)
    return None
