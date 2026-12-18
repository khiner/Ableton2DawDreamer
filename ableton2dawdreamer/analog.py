"""Live Analog's two oscillator/filter/amp paths and their modulation sources."""
from .live_xml import flag, integer, number
from .runtime.parameters import ANALOG_SCALES, knob as knob_position


def unit(node, name):
    return number(node, name, 0, 1)


def knob(node, name):
    return knob_position(unit(node, name))


def scaled(node, field, key):
    return ANALOG_SCALES[key][0](unit(node, field))


def envelope(env):
    sustain = knob(env, "SustainTime")
    return dict(attack=scaled(env, "AttackTime", "attack"), decay=scaled(env, "DecayTime", "decay"),
                sustain=knob(env, "SustainLevel"), release=scaled(env, "ReleaseTime", "release"),
                sustainTime=0 if sustain == 1 else .1*3600**sustain,
                exponential=flag(env, "ExponentialSlope"), loop=integer(env, "Loop", 3),
                freeRun=flag(env, "FreeRun"), legato=flag(env, "Legato"),
                attackVelocity=unit(env, "AttackMod"), velocity=unit(env, "AmpMod"))


def lfo_clock(node, tempo, *, max_hz):
    power, feel = divmod(integer(node, "LFOSync", 23), 3)
    sync = integer(node, "LFOSyncToggle", 1)
    if not sync:
        return .05 * (20*max_hz)**knob(node, "LFOSpeed"), sync
    beats = (24, 16, 32/3)[feel] / 2**power
    return tempo / (60*beats), sync


def keyboard(device, kind):
    analog = kind == "analog"
    count = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)[integer(device, "Polyphony", 9)]
    stack = 2 + 2*integer(device, "KeyboardUnison", 1) if flag(device, "KeyboardUnisonToggle") else 1
    detune = unit(device, "KeyboardDetune")
    tune = 12*integer(device, "Octave", 3, low=-3) + integer(device, "Transpose", 12, low=-12)
    stretch = unit(device, "KeyboardStretch")
    if not analog and stretch != .5:
        stretch = knob_position(stretch)
    controls = dict(tune=tune + unit(device, "KeyboardFineTune") - .5,
                    tracking=1 + .016*(stretch-.5), pitchError=unit(device, "KeyboardError"),
                    unison=stack, spread=12*2**(10*(detune-1)) if detune else 0,
                    delay=.1*unit(device, "KeyboardUnisonDelay"))
    sliding = flag(device, "PortamentoToggle")
    legato = flag(device, "PortamentoLegato") if count == 1 or (sliding and not analog) else 0
    # Analog glides in the host. Tension moves each string's bridge in the voice.
    glide = scaled(device, "PortamentoTime", "glide") if analog and sliding else 0
    if not analog:
        # Time is the exponential time constant, from 0.17 ms to 4.11 s.
        controls["slideTime"] = 4.11 * 24000**(unit(device, "PortamentoTime")-1) if sliding else 0
        controls["legato"] = legato
    patch = dict(kind=kind, voices=count, controls=controls)
    if count == 1:
        patch["mono_schedule"] = dict(legato=bool(legato), glide=glide, exponential=True,
                                      linear_hz=analog, phase_reset=analog,
                                      priority=integer(device, "KeyboardPriority", 2))
    elif glide:
        patch["poly_glide"] = glide
    return patch


MODULATIONS = ("OscillatorEnvAmount", "OscillatorLFOModPitch", "OscillatorLFOModPW",
               "FilterKbdCutoffMod", "FilterKbdQMod", "FilterLFOCutoffMod", "FilterEnvCutoffMod",
               "FilterLFOQMod", "FilterEnvQMod", "AmplifierKbdAmpMod", "AmplifierKbdPanMod",
               "AmplifierLFOAmpMod", "AmplifierLFOPanMod", "AmplifierEnvPanMod")


def automation_fields(device):
    fields = dict(Volume="level", NoiseBalance="noiseBalance", NoiseColor="noiseColor",
                  VibratoSpeed="vibratoHz", VibratoError="vibratoError", VibratoDelay="vibratoDelay",
                  VibratoFadeIn="vibratoFade", KeyboardError="pitchError")
    fields["SignalChain1/FilterToFilter2"] = "serial"
    if flag(device, "NoiseToggle"):
        fields["NoiseLevel"] = "noiseLevel"
    if flag(device, "VibratoToggle"):
        fields["VibratoAmount"] = "vibrato"
    for i in (1, 2):
        path = f"SignalChain{i}/"
        knobs = dict(OscillatorBalance="balance", OscillatorPulseWidth="width", OscillatorEnvTime="pitchTime",
                     FilterCutoffFrequency="cutoff", FilterQFactor="resonance", AmplifierPan="pan",
                     LFOPulseWidth="lfoWidth", LFOPhase="phase", LFODelay="lfoDelay", LFOFadeIn="lfoFade")
        if flag(device, path+"OscillatorToggle"):
            knobs["OscillatorLevel"] = "oscillator"
        if flag(device, path+"AmplifierToggle"):
            knobs["AmplifierLevel"] = "amplifier"
        if not integer(device, path+"LFOSyncToggle", 1):
            knobs["LFOSpeed"] = "lfoHz"
        fields.update({path+key: f"{key}{i}" for key in MODULATIONS})
        fields.update({path+key: f"{label}{i}" for key, label in knobs.items()})
        for j in (0, 1):
            for field, label in dict(AttackTime="attack", DecayTime="decay", ReleaseTime="release",
                                     SustainLevel="sustain", AttackMod="attackVelocity", AmpMod="velocity").items():
                fields[f"{path}Envelope.{j}/{field}"] = f"{label}{i+2*j}"
    return fields


def analog(device, tempo):
    patch = keyboard(device, "analog")
    controls = patch["controls"]
    controls.update(
        bendRange=12 * unit(device, "PitchBendRange"),
        ModWheelTarget=flag(device, "VibratoToggle") * scaled(device, "VibratoModWheel", "vibrato"),
        level=scaled(device, "Volume", "level"),
        noiseLevel=flag(device, "NoiseToggle") * scaled(device, "NoiseLevel", "noiseLevel"),
        noiseColor=scaled(device, "NoiseColor", "noiseColor"), noiseBalance=unit(device, "NoiseBalance"),
        vibrato=flag(device, "VibratoToggle") * scaled(device, "VibratoAmount", "vibrato"),
        vibratoHz=scaled(device, "VibratoSpeed", "vibratoHz"), vibratoError=unit(device, "VibratoError"),
        vibratoFade=scaled(device, "VibratoFadeIn", "vibratoFade"), vibratoDelay=scaled(device, "VibratoDelay", "vibratoDelay"),
    )
    pressure = [(integer(device, f"ChannelPressureTarget{i}", 46), number(device, f"ChannelPressureAmount{i}", -1, 1))
                for i in (1, 2)]
    for i in (1, 2):
        path = device.find(f"SignalChain{i}")
        if path is None:
            raise ValueError(f"missing Analog signal chain {i}")
        frequency, _ = lfo_clock(path, tempo, max_hz=16.7)
        fine = 2*knob(path, "OscillatorDetune") - 128/127
        wave = integer(path, "OscillatorWaveShape", 3)
        # The same knob sets either sub-oscillator level or hard-sync ratio.
        sync = integer(path, "OscillatorMode", 1)
        amount = knob(path, "OscillatorSubAmount")
        settings = dict(
            ChannelPressureTarget=12 * sum(amount for target, amount in pressure if target == (7, 27)[i-1]),
            wave=wave, multiplier=20**amount if sync and wave in (1, 2) else 1,
            pitch=12*integer(path, "OscillatorOct", 3, low=-3) + integer(path, "OscillatorSemi", 12, low=-12)
                  + 3*fine*abs(fine),
            keyTrack=4*unit(path, "OscillatorModulation1")**2, width=unit(path, "OscillatorPulseWidth"),
            sub=10**(2*(amount-1)) if amount and not sync and wave != 3 else 0,
            balance=unit(path, "OscillatorBalance"),
            oscillator=flag(path, "OscillatorToggle") * scaled(path, "OscillatorLevel", "oscillator"),
            pitchTime=scaled(path, "OscillatorEnvTime", "pitchTime"),
            filterOn=flag(path, "FilterToggle"), mode=integer(path, "FilterType", 9),
            drive=integer(path, "FilterDrive", 6), cutoff=knob(path, "FilterCutoffFrequency"),
            resonance=knob(path, "FilterQFactor"),
            amplifier=flag(path, "AmplifierToggle") * scaled(path, "AmplifierLevel", "amplifier"),
            pan=unit(path, "AmplifierPan"), lfo=flag(path, "LFOToggle"), lfoHz=frequency,
            lfoReset=flag(path, "LFOGateReset"), lfoShape=integer(path, "LFOWaveShape", 4),
            lfoWidth=unit(path, "LFOPulseWidth"), phase=unit(path, "LFOPhase"),
            lfoFade=scaled(path, "LFOFadeIn", "lfoFade"), lfoDelay=scaled(path, "LFODelay", "lfoDelay"),
        )
        for field in MODULATIONS:
            settings[field] = number(path, field, -1, 1)
        controls.update({f"{k}{i}": v for k, v in settings.items()})
        for index in (0, 1):
            env = path.find(f"Envelope.{index}")
            if env is None:
                raise ValueError(f"missing Analog envelope {i}/{index}")
            controls.update({f"{k}{i+2*index}": v for k, v in envelope(env).items()})
    controls["serial"] = unit(device, "SignalChain1/FilterToFilter2")
    controls["linked"] = flag(device, "SignalChain2/FilterControllee")
    return patch
