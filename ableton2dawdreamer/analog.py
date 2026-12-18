"""Live Analog's two oscillator/filter/amp paths and their modulation sources."""
from .live_xml import flag, integer, number
from .runtime.physical import knob as knob_position


def unit(node, name):
    return number(node, name, 0, 1)


def knob(node, name):
    return knob_position(unit(node, name))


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
    glide = seconds(device, "PortamentoTime") if analog and sliding else 0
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


def analog(device, tempo):
    patch = keyboard(device, "analog")
    controls = patch["controls"]
    controls.update(
        level=knob(device, "Volume")**2,
        noiseLevel=flag(device, "NoiseToggle") * level(device, "NoiseLevel", 3),
        noiseColor=20*1000**unit(device, "NoiseColor"), noiseBalance=unit(device, "NoiseBalance"),
        vibrato=flag(device, "VibratoToggle") * 2*unit(device, "VibratoAmount")**5,
        vibratoHz=.1 + 10*unit(device, "VibratoSpeed"), vibratoError=unit(device, "VibratoError"),
        vibratoFade=5*unit(device, "VibratoFadeIn")**2, vibratoDelay=5*unit(device, "VibratoDelay")**2,
    )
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
            wave=wave, multiplier=20**amount if sync and wave in (1, 2) else 1,
            pitch=12*integer(path, "OscillatorOct", 3, low=-3) + integer(path, "OscillatorSemi", 12, low=-12)
                  + 3*fine*abs(fine),
            keyTrack=4*unit(path, "OscillatorModulation1")**2, width=unit(path, "OscillatorPulseWidth"),
            sub=10**(2*(amount-1)) if amount and not sync and wave != 3 else 0,
            balance=unit(path, "OscillatorBalance"),
            oscillator=flag(path, "OscillatorToggle") * level(path, "OscillatorLevel", 3),
            pitchTime=.01*1024**knob(path, "OscillatorEnvTime"),
            filterOn=flag(path, "FilterToggle"), mode=integer(path, "FilterType", 9),
            drive=integer(path, "FilterDrive", 6), cutoff=knob(path, "FilterCutoffFrequency"),
            resonance=knob(path, "FilterQFactor"),
            amplifier=flag(path, "AmplifierToggle") * level(path, "AmplifierLevel", 2),
            pan=unit(path, "AmplifierPan"), lfo=flag(path, "LFOToggle"), lfoHz=frequency,
            lfoReset=flag(path, "LFOGateReset"), lfoShape=integer(path, "LFOWaveShape", 4),
            lfoWidth=unit(path, "LFOPulseWidth"), phase=unit(path, "LFOPhase"),
            lfoFade=5*unit(path, "LFOFadeIn")**2, lfoDelay=5*unit(path, "LFODelay")**2,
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
    controls["serial"] = unit(device, "SignalChain1/FilterToFilter2")
    controls["linked"] = flag(device, "SignalChain2/FilterControllee")
    return patch
