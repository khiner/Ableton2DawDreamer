"""Live Analog's two oscillator/filter/amp paths and their modulation sources."""
from .live_xml import flag, integer, number


def knob(node, name):
    """Map the two equal halves of a saved knob onto Live's 0..127 scale."""
    x = number(node, name, 0, 1)
    return min(128*x, 1+126*x)/127


def level(node, field, maximum):
    # The three source faders cover -40 dB to 3x. The VCAs top out at 2x.
    return .01 * (maximum*100)**knob(node, field)


def seconds(node, field):
    return .005 * 3000**knob(node, field)


def envelope(env):
    sustain = knob(env, "SustainTime")
    return dict(attack=seconds(env, "AttackTime"), decay=seconds(env, "DecayTime"),
                sustain=knob(env, "SustainLevel"), release=seconds(env, "ReleaseTime"),
                sustainTime=0 if sustain == 1 else .1*3600**sustain,
                exponential=flag(env, "ExponentialSlope"), loop=integer(env, "Loop", 3),
                freeRun=flag(env, "FreeRun"), legato=flag(env, "Legato"),
                attackVelocity=number(env, "AttackMod", 0, 1), velocity=number(env, "AmpMod", 0, 1))


def analog(device, tempo):
    def unit(name):
        return number(device, name, 0, 1)

    count = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)[integer(device, "Polyphony", 9)]
    stack = 2 + 2*integer(device, "KeyboardUnison", 1) if flag(device, "KeyboardUnisonToggle") else 1
    detune = unit("KeyboardDetune")
    tune = 12*integer(device, "Octave", 3, low=-3) + integer(device, "Transpose", 12, low=-12)
    controls = dict(
        level=knob(device, "Volume")**2, tune=tune + unit("KeyboardFineTune") - .5,
        tracking=1 + .016*(unit("KeyboardStretch")-.5), pitchError=unit("KeyboardError"),
        unison=stack, spread=12*2**(10*(detune-1)) if detune else 0, delay=.1*unit("KeyboardUnisonDelay"),
        noiseLevel=flag(device, "NoiseToggle") * level(device, "NoiseLevel", 3),
        noiseColor=20*1000**unit("NoiseColor"), noiseBalance=unit("NoiseBalance"),
        vibrato=flag(device, "VibratoToggle") * 2*unit("VibratoAmount")**5,
        vibratoHz=.1 + 10*unit("VibratoSpeed"), vibratoError=unit("VibratoError"),
        vibratoFade=5*unit("VibratoFadeIn")**2, vibratoDelay=5*unit("VibratoDelay")**2,
    )
    for i in (1, 2):
        path = device.find(f"SignalChain{i}")
        if path is None:
            raise ValueError(f"missing Analog signal chain {i}")
        def read(name):
            return number(path, name, 0, 1)

        division, feel = divmod(integer(path, "LFOSync", 23), 3)
        beats = (24, 16, 32/3)[feel] / 2**division
        frequency = tempo/(60*beats) if integer(path, "LFOSyncToggle", 1) else .05*334**knob(path, "LFOSpeed")
        fine = 2*knob(path, "OscillatorDetune") - 128/127
        wave = integer(path, "OscillatorWaveShape", 3)
        # The same knob sets either sub-oscillator level or hard-sync ratio.
        sync = integer(path, "OscillatorMode", 1)
        amount = knob(path, "OscillatorSubAmount")
        settings = dict(
            wave=wave, multiplier=20**amount if sync and wave in (1, 2) else 1,
            pitch=12*integer(path, "OscillatorOct", 3, low=-3) + integer(path, "OscillatorSemi", 12, low=-12)
                  + 3*fine*abs(fine),
            keyTrack=4*read("OscillatorModulation1")**2, width=read("OscillatorPulseWidth"),
            sub=10**(2*(amount-1)) if amount and not sync and wave != 3 else 0,
            balance=read("OscillatorBalance"),
            oscillator=flag(path, "OscillatorToggle") * level(path, "OscillatorLevel", 3),
            pitchTime=.01*1024**knob(path, "OscillatorEnvTime"),
            filterOn=flag(path, "FilterToggle"), mode=integer(path, "FilterType", 9),
            drive=integer(path, "FilterDrive", 6), cutoff=knob(path, "FilterCutoffFrequency"),
            resonance=knob(path, "FilterQFactor"),
            amplifier=flag(path, "AmplifierToggle") * level(path, "AmplifierLevel", 2),
            pan=read("AmplifierPan"), lfo=flag(path, "LFOToggle"), lfoHz=frequency,
            lfoReset=flag(path, "LFOGateReset"), lfoShape=integer(path, "LFOWaveShape", 4),
            lfoWidth=read("LFOPulseWidth"), phase=read("LFOPhase"),
            lfoFade=5*read("LFOFadeIn")**2, lfoDelay=5*read("LFODelay")**2,
        )
        for field in ("OscillatorEnvAmount", "OscillatorLFOModPitch", "OscillatorLFOModPW",
                      "FilterKbdCutoffMod", "FilterKbdQMod", "FilterLFOCutoffMod", "FilterEnvCutoffMod",
                      "FilterLFOQMod", "FilterEnvQMod", "AmplifierKbdAmpMod", "AmplifierKbdPanMod",
                      "AmplifierLFOAmpMod", "AmplifierLFOPanMod", "AmplifierEnvPanMod"):
            settings[field] = number(path, field, -1, 1)
        controls.update({f"{k}{i}": v for k, v in settings.items()})
        for index in (0, 1):
            env = path.find(f"Envelope.{index}")
            if env is None:
                raise ValueError(f"missing Analog envelope {i}/{index}")
            controls.update({f"{k}{i+2*index}": v for k, v in envelope(env).items()})
    controls["serial"] = number(device, "SignalChain1/FilterToFilter2", 0, 1)
    controls["linked"] = flag(device, "SignalChain2/FilterControllee")
    glide = seconds(device, "PortamentoTime") if flag(device, "PortamentoToggle") else 0
    patch = dict(kind="analog", voices=count, controls=controls)
    if count == 1:
        patch["mono_schedule"] = dict(legato=bool(flag(device, "PortamentoLegato")),
                                      glide=glide, exponential=True, linear_hz=True, phase_reset=True,
                                      priority=integer(device, "KeyboardPriority", 2))
    elif glide:
        patch["poly_glide"] = glide
    return patch
