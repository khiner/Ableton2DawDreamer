"""Import Corpus and Collision resonators from Live 12."""
from .live_xml import Parameter, automation_targets, read_controls, SYNC_BEATS, flag, integer, midi_sidechain, number
from .runtime.physical import knob


def body_parameters(effect=False):
    return dict(
        transpose=Parameter("Transpose", number, -48, 48), fine=Parameter("FineTranspose", number, -100, 100),
        decay=Parameter("Decay", number, 0, 1), release=Parameter("DecayOnNoteOff", number, 0, 1),
        material=Parameter("FreqDamping" if effect else "Damp", number, -1, 1),
        radius=Parameter("Radius", number, 0, 1), opening=Parameter("TubeOpening", number, 0, 1),
        brightness=Parameter("AmpFreq", number, -1, 1), stretch=Parameter("Inharmonics", number, -1, 1),
        bleed=Parameter("Bleed", number, 0, 1), hit=Parameter("ExcitationX" if effect else "HitX", number, 0, 1),
        left=Parameter("ListeningXL", number, 0, 1), right=Parameter("ListeningXR", number, 0, 1))


def body(node, *, effect=False):
    # Geometry determines the generated bank of resonant modes.
    return dict(read_controls(node, body_parameters(effect)),
                shape=integer(node, "ResonanceType" if effect else "Type", 6),
                quality=integer(node, "ResonatorQuality" if effect else "Quality", 3),
                ratio=number(node, "Ratio", 0, 1))


CORPUS = automation_targets(body_parameters(True)) | dict(
    On=("active", "BoolEvent"), Frequency="frequency", DryWet="wet", Drive="drive", StereoWidth="width",
    Detune="detune", FilterMidFreq="center", FilterBandWidth="bandwidth", LfoSpin="spin", LfoPhase="phase",
    LfoOffset="offset", LfoAmount="depth")

EXCITERS = (("Mallet", ("Volume", "Stiffness", "NoiseAmount"), ("NoiseColor",)),
            ("Noise", ("Volume", "Freq"), ("Q", "Attack", "Decay", "Sustain", "Release")))
COLLISION = {"Volume": "level", "Noise/EnvToFreq": "noiseSweep"}
for name, modulated, fixed in EXCITERS:
    for field in (*modulated, *fixed):
        COLLISION[name+"/"+field] = name.lower()+field
    for field in modulated:
        for route in ("KeyTo"+field, "VelTo"+field):
            COLLISION[name+"/"+route] = name.lower()+route
for index in ("1", "2"):
    for path, control in (automation_targets(body_parameters()) | dict(
            Volume="volume", Pan="pan", KeyToTranspose="tuning", StartTranspose="pitchEnv",
            StartTime="pitchTime", RandomToHitX="randomHit")).items():
        COLLISION[f"Resonator{index}/{path}"] = control+index
    COLLISION[f"Lfo{index}/Amount"] = "depth"+index
    COLLISION[f"Lfo{index}/Phase"] = "phase"+index


def lfo(node, tempo, prefix=""):
    sync = integer(node, prefix+"Sync", 1)
    division = integer(node, prefix+"SyncRate", 21)
    rate = number(node, prefix+"Rate", 0, 1)
    return dict(lfoOn=flag(node, prefix+"OnOff"), wave=integer(node, prefix+"Type", 6),
                speed=tempo/(60*SYNC_BEATS[division]) if sync else .01*1000**knob(rate),
                depth=number(node, prefix+"Amount", 0, 1))


def corpus(dev, tempo):
    source = midi_sidechain(dev)
    c = body(dev, effect=True) | lfo(dev, tempo, "Lfo")
    c.update(frequency=number(dev, "Frequency", 0, 1), detune=number(dev, "Detune", -1, 1),
             stereo=integer(dev, "LfoStereoMode", 1), spin=number(dev, "LfoSpin", -1, 1),
             phase=number(dev, "LfoPhase", -360, 360), offset=number(dev, "LfoOffset", -360, 360),
             band=flag(dev, "FilterOn"), center=number(dev, "FilterMidFreq", 20, 20000),
             bandwidth=number(dev, "FilterBandWidth", 0, 12), drive=number(dev, "Drive", 0, 1),
             width=number(dev, "StereoWidth", 0, 1), wet=number(dev, "DryWet", 0, 1),
             trackPitch=int(bool(source) and flag(dev, "MidiPitch")),
             trackGate=int(bool(source) and flag(dev, "MidiGate")))
    effect = dict(kind="corpus", controls=c)
    if source:
        source.update(high=not integer(dev, "MidiMode", 1), bend_range=integer(dev, "PitchBendRange", 48))
        effect["midi_source"] = source
    return effect


def collision(dev, tempo):
    voices = integer(dev, "Polyphony", 8)
    c = dict(level=number(dev, "Volume", 0, 1), parallel=integer(dev, "ResonatorOrder", 1),
             bendRange=integer(dev, "PitchBendRange", 48))
    for source, count in (("PitchBend", 1), ("ModWheel", 2), ("ChannelPressure", 2)):
        for slot in range(1, count+1):
            path = f"{source}Target{slot}"
            c[path] = integer(dev, path+"/Target", 17)
            c[f"{source}Amount{slot}"] = number(dev, path+"/Amount", -5, 5)
    for name, modulated, fixed in EXCITERS:
        prefix = name.lower()
        c[prefix+"On"] = flag(dev, name+"/OnOff")
        for field in (*modulated, *fixed):
            c[prefix+field] = number(dev, name+"/"+field, 0, 1)
        for field in modulated:
            for route in ("KeyTo"+field, "VelTo"+field):
                c[prefix+route] = number(dev, name+"/"+route, -5, 5)
    c["noiseMode"] = integer(dev, "Noise/FilterType", 3)
    c["noiseSweep"] = number(dev, "Noise/EnvToFreq", -5, 5)
    for i in ("1", "2"):
        node = dev.find("Resonator"+i)
        osc = dev.find("Lfo"+i)
        if node is None or osc is None:
            raise ValueError(f"missing Collision resonator or LFO {i}")
        settings = body(node) | lfo(osc, tempo)
        settings.update(enabled=flag(node, "OnOff"), tuning=number(node, "KeyToTranspose", -2, 2),
                        pitchEnv=number(node, "StartTranspose", -1, 1), pitchTime=number(node, "StartTime", 0, 1),
                        randomHit=number(node, "RandomToHitX", 0, 1), pan=number(node, "Pan", -1, 1),
                        volume=number(node, "Volume", 0, 1), reset=flag(osc, "Retrigger"),
                        phase=number(osc, "Phase", -360, 360), keyRate=number(osc, "KeyToRate", -5, 5),
                        velDepth=number(osc, "VelToAmount", -5, 5))
        for field in ("Decay", "Damp", "Radius", "Pan"):
            settings["key"+field] = number(node, "KeyTo"+field, -5, 5)
        for field in ("StartTranspose", "Decay", "Damp", "Radius", "Inharmonics", "TubeOpening"):
            settings["vel"+field] = number(node, "VelTo"+field, -5, 5)
        c.update({k+i: v for k, v in settings.items()})
        for j in ("1", "2"):
            prefix = "Target"+j+"/"
            c["target"+i+j] = integer(osc, prefix+"Target", 17)
            c["amount"+i+j] = number(osc, prefix+"Amount", -5, 5)
    return dict(kind="collision", voices=max(1, 2*voices), retrigger=bool(flag(dev, "Retrigger")), controls=c)
