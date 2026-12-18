"""Live 12 Sampler voice, modulation and loop parameters."""

from .live_xml import SYNC_BEATS, flag, integer, number, require, value
from .operator_envelopes import LEVEL_STAGES, OPERATOR_SYNC_BEATS, stage_controls, synced_seconds
from .operator_oscillators import VOICE_COUNTS

# Sampler's current filter resonance follows the old Q slot in the saved list.
DESTINATIONS = (
    None, "selector", "offset", "loop_start", "loop_length", "release_start",
    "pitch", "sample_pitch", "osc_pitch", "pitch_depth", "osc_volume", "shaper",
    "cutoff", None, "resonance", "morph", "drive", "filter_depth", "volume", "pan",
    "time", "lfo_rate", "lfo_volume", "lfo_pan", "lfo_filter", "lfo_pitch",
    "lfo2_rate", "lfo2_a", "lfo2_b", "lfo3_rate", "lfo3_a", "lfo3_b",
)


def routes(node):
    outputs = []
    for index in range(2):
        port = node.find(f"ModConnections.{index}")
        amount = number(port, "Amount", -100, 100)
        target = integer(port, "Connection", len(DESTINATIONS)-1)
        if not target or not amount:
            continue
        if DESTINATIONS[target] is None:
            raise ValueError(f"unsupported Sampler modulation destination {target}")
        outputs.append([DESTINATIONS[target], amount / 100, "ab"[index]])
    return outputs


def envelope(node, tempo):
    mode = integer(node, "LoopMode", 4)
    stages = stage_controls(lambda path, a, b: number(node, path, a, b), "", label=str.lower)
    stages.update(levels=[number(node, s + "Level", -1, 1) for s in LEVEL_STAGES],
                  mode=mode, velocity=number(node, "TimeVelScale", -100, 100)/100)
    if mode == 1:
        stages["loop"] = number(node, "LoopTime", 0, 20000)/1000
    if mode in (2, 3):
        stages["period"] = synced_seconds(integer(node, "RepeatTime", len(OPERATOR_SYNC_BEATS)-1), tempo)
    return stages


def automation_fields(device):
    fields = {"Player/SampleSelector": "selector", "Pitch/PitchLfoAmount": "lfo_pitch",
              "Pitch/TransposeKey": "semitones", "Pitch/TransposeFine": "cents",
              "Globals/SpreadAmount": "spread", "Pitch/Envelope/Slot/Value/SimplerPitchEnvelope/Amount": "pitch_depth"}
    for key, path in dict(volume="Volume", pan="Panorama", pan_key="PanoramaKeyScale", pan_random="PanoramaRnd",
                          sensitivity="VolumeVelScale", volume_key="VolumeKeyScale", lfo_pan="PanoramaLfoAmount",
                          lfo_volume="VolumeLfoAmount").items():
        fields["VolumeAndPan/"+path] = key
    base = "Filter/Slot/Value/SimplerFilter/"
    for key, path in dict(cutoff="Freq", resonance="Res", morph="X", drive="Drive", filter_key="ModByPitch",
                          filter_vel="ModByVelocity", lfo_filter="ModByLfo", filter_depth="Envelope/Amount").items():
        fields[base+path] = key
    shaper = device.find("Shaper/Slot/Value/*")
    if shaper is not None:
        fields[f"Shaper/Slot/Value/{shaper.tag}/Amount"] = "amount"
    for key, path in (("amp", "VolumeAndPan/Envelope/"), ("filter_env", base+"Envelope/"),
                      ("pitch_env", "Pitch/Envelope/Slot/Value/SimplerPitchEnvelope/")):
        for stage in LEVEL_STAGES:
            fields[path+stage+"Level"] = key+"."+stage.lower()+"Level"
            if stage != "Sustain":
                fields[path+stage+"Time"] = key+"."+stage.lower()
                fields[path+stage+"Slope"] = key+"."+stage.lower()+"Slope"
    return fields


def sampler(device, tempo, automation=()):
    require(device, {"Globals/IsSimpler": "false", "Globals/LegacyMode": "false"})

    def num(path, low, high):
        return number(device, path, low, high)

    def slot(path):
        if flag(device, path + "/IsOn"):
            node = device.find(path + "/Slot/Value/*")
            if node is None:
                raise ValueError("missing Sampler " + path)
            return node

    g = device.find("Globals")
    a = device.find("VolumeAndPan")
    controls = dict(
        volume=number(a, "Volume", -120, 36), sensitivity=number(a, "VolumeVelScale", 0, 1),
        volume_key=max(0, number(a, "VolumeKeyScale", -1, 1)), pan=number(a, "Panorama", -1, 1),
        pan_key=number(a, "PanoramaKeyScale", -1, 1), pan_random=number(a, "PanoramaRnd", 0, 1),
        amp=envelope(a.find("Envelope"), tempo),
        transpose=(0 if "semitones" in automation else num("Pitch/TransposeKey", -48, 48))
                  + (0 if "cents" in automation else num("Pitch/TransposeFine", -50, 50)/100),
        bend_range=number(g, "PitchBendRange", 0, 24), spread=number(g, "SpreadAmount", 0, 100),
        note_bend_range=number(g, "MpePitchBendRange", 0, 96),
        time=number(g, "EnvScale/EnvTime", -100, 100)/100,
        time_key=number(g, "EnvScale/EnvTimeKeyScale", -100, 100)/100,
        time_attack=flag(g, "EnvScale/EnvTimeIncludeAttack"),
        selector=num("Player/SampleSelector", 0, 127), reverse=flag(device, "Player/Reverse"),
        interpolation=integer(device, "Player/InterpolationMode", 3),
        power=flag(device, "Player/UseConstPowCrossfade"),
    )
    key_shift = integer(g, "KeyZoneShift", 48, low=-48)
    sample_map = device.find("Player/MultiSampleMap")
    patch = dict(kind="sampler", controls=controls, key_shift=key_shift,
                 voices=VOICE_COUNTS[integer(g, "NumVoices", len(VOICE_COUNTS)-1)],
                 retrigger=bool(flag(g, "RetriggerMode")), glide=integer(g, "PortamentoMode", 2),
                 glide_time=number(g, "PortamentoTime", 0, 60000)/1000,
                 power=integer(sample_map, "LayerCrossfade", 1))
    if flag(sample_map, "RoundRobin"):
        reset = integer(sample_map, "RoundRobinResetPeriod", 8)
        patch.update(round_robin=integer(sample_map, "RoundRobinMode", 3),
                     reset_beats=2**(reset-1) if reset else 0,
                     seed=int(value(sample_map, "RoundRobinRandomSeed", "0")))
    if (osc := slot("Player/SubOsc")) is not None:
        fixed = flag(osc, "IsFixedFreq")
        controls["osc"] = dict(
            am=integer(osc, "Mode", 1), wave=integer(osc, "Type", 20),
            level=number(osc, "Volume", 0, 1), sensitivity=number(osc, "VolumeVelScale", 0, 1),
            fixed=fixed, envelope=envelope(osc.find("Envelope"), tempo))
        if fixed:
            controls["osc"]["hz"] = number(osc, "FreqFixed", 0, 20000)*10**(integer(osc, "FreqFixedMul", 6)-3)
        else:
            coarse = integer(osc, "TuneCoarse", 48, low=-2)
            ratio = coarse if coarse > 0 else 2**(coarse-1)
            controls["osc"]["ratio"] = ratio * (1+number(osc, "TuneFine", 0, 1000)/1000)
    if (pitch := slot("Pitch/Envelope")) is not None:
        controls.update(pitch_env=envelope(pitch, tempo), pitch_depth=number(pitch, "Amount", -48, 48))
    if (f := slot("Filter")) is not None:
        shape = integer(f, "Type", 4)
        controls.update(filter=shape, steep=flag(f, "Slope"), cutoff=number(f, "Freq", 10, 24000),
                        resonance=number(f, "Res", 0, 1.25), morph=number(f, "X", 0, 1),
                        circuit=integer(f, "CircuitLpHp" if shape < 2 else "CircuitBpNoMo", 4),
                        drive=number(f, "Drive", 0, 36), filter_key=number(f, "ModByPitch", 0, 1),
                        filter_vel=number(f, "ModByVelocity", 0, 1), lfo_filter=number(f, "ModByLfo", 0, 24))
        env = f.find("Envelope")
        if flag(env, "IsOn"):
            controls.update(filter_env=envelope(env, tempo), filter_depth=number(env, "Amount", -72, 72))
    if (shaper := slot("Shaper")) is not None:
        controls.update(shaper=integer(shaper, "Type", 3), amount=number(shaper, "Amount", 0, 100)/100,
                        after=flag(shaper, "Structure"))

    matrix = {}
    for tag, key in (("KeyDst", "key"), ("VelDst", "velocity"), ("RelVelDst", "release"),
                     ("MidiCtrl.0", "channel_pressure"), ("MidiCtrl.1", "pitch_bend"),
                     ("MidiCtrl.2", "cc1"), ("MidiCtrl.3", "cc4"),
                     ("MidiCtrl.4", "slide"), ("MidiCtrl.5", "note_bend")):
        if connections := routes(device.find(tag)):
            matrix[key] = connections
    if (aux := slot("AuxEnv")) is not None:
        controls["aux"] = envelope(aux, tempo)
        matrix["aux"] = routes(aux.find("ModDst"))
    for tag, key in (("Lfo", "lfo"), ("AuxLfos.0", "lfo2"), ("AuxLfos.1", "lfo3")):
        if (lfo := slot(tag)) is None:
            continue
        rate = (tempo/(60*SYNC_BEATS[-1-integer(lfo, "BeatRate", len(SYNC_BEATS)-1)])
                if integer(lfo, "RateType", 1) else number(lfo, "Frequency", .001, 1000))
        spin = integer(lfo, "StereoMode", 1)
        controls[key] = dict(wave=integer(lfo, "Type", 5), rate=rate, retrigger=flag(lfo, "Retrigger"),
                             smooth=number(lfo, "Smooth", 0, 1),
                             attack=number(lfo, "Attack", 0, 60000)/1000,
                             offset=number(lfo, "Offset", 0, 360)/360,
                             key=number(lfo, "FrequencyKeyScale", 0, 1), phase=0 if spin else number(lfo, "Phase", 0, 360)/360,
                             spin=number(lfo, "Spin", -100, 100) if spin else 0)
        if key == "lfo":
            controls.update(lfo_pitch=num("Pitch/PitchLfoAmount", 0, 1),
                            lfo_pan=number(a, "PanoramaLfoAmount", 0, 1), lfo_volume=number(a, "VolumeLfoAmount", 0, 1))
        else:
            matrix[key] = routes(lfo.find("ModDst"))
    patch["matrix"] = matrix
    return patch


def loops(part, layer):
    for name, field in (("SustainLoop", "sustain_loop"), ("ReleaseLoop", "release_loop")):
        node = part.find(name)
        mode = integer(node, "Mode", 2 if name == "SustainLoop" else 3)
        if name == "SustainLoop" and not mode:
            return
        if mode == 3:
            continue
        if not mode:
            layer[field] = None
            continue
        # The loop may reach back before the initial sample offset.
        low = integer(node, "Start", layer["end"]-1)
        if name == "SustainLoop" and flag(part, "Link"):
            layer["start"] = low
        high = integer(node, "End", layer["end"], low=low)
        layer[field] = dict(mode=mode, start=low, end=min(layer["end"], high+1),
                            fade=number(node, "Crossfade", 0, 1e9), detune=number(node, "Detune", -100, 100))
