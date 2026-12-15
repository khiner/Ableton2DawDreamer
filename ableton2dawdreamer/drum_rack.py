"""Build a native Live 12 Drum Rack preset from a sample-based SFZ map."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache
import gzip
from itertools import groupby
import math
from pathlib import Path
from struct import unpack
import xml.etree.ElementTree as ET

from .drum_map import _key, _number, drum_map, takes, velocity_curve
from .sample_assets import sample_info


def _fields(parent, **fields):
    for key, value in fields.items():
        ET.SubElement(parent, key, Value=str(value).lower() if isinstance(value, bool) else str(value))


def _manual(parent, **controls):
    for key, value in controls.items():
        _fields(ET.SubElement(parent, key), Manual=value)


def _device(preset, tag):
    _fields(preset, OverwriteProtectionNumber=3077)
    device = ET.SubElement(ET.SubElement(preset, "Device"), tag, Id="0")
    ET.SubElement(preset, "PresetRef")
    _manual(device, On=True)
    return device


def _wav_loop(path):
    """Read the first RIFF sampler loop without scanning the PCM data."""
    with path.open("rb") as source:
        header = source.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            return None
        limit = min(path.stat().st_size, 8 + unpack("<I", header[4:8])[0])
        while source.tell() + 8 <= limit:
            kind, size = unpack("<4sI", source.read(8))
            next_chunk = source.tell() + size + size % 2
            if source.tell() + size > limit:
                break
            if kind == b"smpl":
                if size < 36:
                    raise ValueError(f"truncated WAV loop metadata: {path.name}")
                count = unpack("<9I", source.read(36))[7]
                if not count:
                    return None
                if size < 36 + 24 * count:
                    raise ValueError(f"truncated WAV loop metadata: {path.name}")
                # SFZ uses the first embedded loop's bounds, not its RIFF direction.
                _, _, start, end, _, _ = unpack("<6I", source.read(24))
                return start, end
            source.seek(next_chunk)
    return None


def _write_loop(part, region, info, start, end):
    mode = region.get("loop_mode")
    if mode not in ("loop_continuous", "loop_sustain"):
        return
    low, high = start, end
    if info.format in ("WAV", "WAVEX") and not {"loop_start", "loop_end"} <= region.keys():
        low, high = _wav_loop(region["sample"]) or (low, high)
    low = int(region.get("loop_start", low))
    high = int(region.get("loop_end", high))
    if not 0 <= low < high <= end or high < start:
        raise ValueError(f"invalid loop_start/loop_end for {region['sample'].name}")
    _fields(part, Link=False)
    _fields(ET.SubElement(part, "SustainLoop"), Mode=1, Start=low, End=high,
            Crossfade=0, Detune=0)
    # Live's Same as Sustain (3) keeps looping through the release envelope.
    _fields(ET.SubElement(part, "ReleaseLoop"), Mode=3 if mode == "loop_continuous" else 0)


def _part(parts, note, layer, info, slope, curve, selector):
    region, velocity = layer.region, layer.velocity
    play = 60 if layer.play_key is None else layer.play_key
    path = region["sample"]
    start, end = int(region.get("offset", 0)), int(region.get("end", info.frames - 1))
    if not 0 <= start <= end < info.frames:
        raise ValueError(f"invalid offset/end for {path.name}")
    # Cancel the internal take key so it selects a recording without transposing it.
    root = _key(region.get("pitch_keycenter", "60"))
    track = _number(region, "pitch_keytrack", 100, -1200, 1200)
    cents = (note - root) * track + int(region.get("transpose", 0)) * 100
    cents += _number(region, "tune", 0, -9600, 9600)
    semitones = round(cents / 100)
    if not 0 <= play - semitones <= 127:
        raise ValueError(f"pitch outside MIDI root key range for {path.name}")
    db = sum(float(region.get(field, 0))
             for field in ("global_volume", "master_volume", "group_volume", "volume"))
    if not math.isfinite(db):
        raise ValueError(f"non-finite SFZ gain for {path.name}")
    try:
        volume = layer.gain * 10 ** (db / 20) * (_number(region, "amplitude", 100, 0, 100) / 100)
    except OverflowError as error:
        raise ValueError(f"SFZ gain overflows linear volume for {path.name}") from error
    if curve is not None:
        center = (velocity[0] + velocity[1]) // 2
        volume *= curve[center] * 10 ** ((127-center)*slope/20)
    if not math.isfinite(volume):
        raise ValueError(f"SFZ gain overflows linear volume for {path.name}")
    part = ET.SubElement(parts, "MultiSamplePart", Id=str(len(parts)))
    _fields(part, Name=region.get("region_label", path.stem), IsActive=True,
            RootKey=play - semitones, Detune=cents - semitones * 100, TuneScale=100,
            Panorama=_number(region, "pan", 0, -100, 100) / 100, Volume=volume,
            SampleStart=start, SampleEnd=end)
    full = (0, 127, 0, 127)
    keys = full if layer.play_key is None else (play,) * 4
    lo, hi = selector
    for name, (low, high, left, right) in (("KeyRange", keys), ("VelocityRange", velocity),
                                           ("SelectorRange", (lo, hi, lo, hi))):
        _fields(ET.SubElement(part, name), Min=low, Max=high, CrossfadeMin=left, CrossfadeMax=right)
    sample = ET.SubElement(part, "SampleRef")
    _fields(ET.SubElement(sample, "FileRef"), RelativePathType=1, Path=path, Type=2)
    _fields(sample, DefaultDuration=info.frames, DefaultSampleRate=info.samplerate)
    _fields(ET.SubElement(part, "SampleWarpProperties"), IsWarped=False)
    _write_loop(part, region, info, start, end)
    return (end - start + 1) / info.samplerate * 2 ** (-cents / 1200)


def _preset(devices, tag):
    return _device(ET.SubElement(devices, "AbletonDevicePreset", Id=str(len(devices))), tag)


def _mixer(branch):
    _preset(ET.SubElement(branch, "MixerPreset"), "AudioBranchMixerDevice")


def _envelope_ms(seconds, name, warnings):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    if seconds > 60:
        warnings.add(f"limited {name} to Live's 60-second envelope maximum")
    return min(seconds, 60) * 1000


def _random_device(devices, count, *, alternate=False):
    random = _preset(devices, "MidiRandom")
    _manual(random, Chance=1, Choices=count, Scale=1, Sign=0, Alternate=alternate, UseCurrentScale=False)


def _sequence(devices, layers):
    """Use a shared take key if native RR cannot express the authored zones."""
    ends = {}
    native = True
    for (pedal, velocity), items in groupby(layers, key=lambda l: (l.pedal, l.velocity)):
        band = list(items)
        complete = all(l.length == len(band) and l.position == i for i, l in enumerate(band, 1))
        native &= complete and velocity[0] > ends.get(pedal, 0)
        ends[pedal] = max(ends.get(pedal, 0), velocity[1])
    if native:
        return True, layers
    period = math.lcm(*(layer.length for layer in layers))
    if period > 24:
        raise ValueError("shared sequence exceeds MIDI Random's 24 choices")
    _random_device(devices, period, alternate=True)
    return False, [replace(layer, play_key=60+i) for layer in layers
                   for i in range(layer.position-1, period, layer.length)]


def _player(devices, note, name, layers, inspect, warnings, macro=None):
    layers.sort(key=lambda l: (l.pedal, l.velocity, l.chance, l.position))
    first = layers[0]
    region = first.region
    random = first.chance != (0, 1) and first.play_key is None
    cycle, layers = _sequence(devices, layers) if first.length > 1 else (False, layers)
    shape = region.get("xf_velcurve", "power")
    if shape not in ("power", "gain"):
        raise ValueError("expected xf_velcurve=power or gain")
    slope, _ = velocity_curve(region, warnings)
    mode = region.get("loop_mode", "no_loop")
    if mode not in ("one_shot", "no_loop", "loop_continuous", "loop_sustain"):
        raise ValueError(f"unsupported loop_mode={mode}")
    multi = len(layers) > 1 or layers[0].play_key is not None or mode in ("loop_continuous", "loop_sustain")
    device = _preset(devices, "MultiSampler" if multi else "OriginalSimpler")
    _fields(device, UserName=name)
    player = ET.SubElement(device, "Player")
    _manual(player, Snap=False)
    if macro is not None:
        _bind(player, "SampleSelector", macro)
    sample_map = ET.SubElement(player, "MultiSampleMap")
    parts = ET.SubElement(sample_map, "SampleParts")
    _fields(sample_map, LayerCrossfade=int(shape == "power"), RoundRobin=cycle or random,
            RoundRobinMode=3 if random else 0, RoundRobinResetPeriod=0)
    longest, previous = 0, {}
    for (pedal, velocity), items in groupby(layers, key=lambda l: (l.pedal, l.velocity)):
        band = list(items)
        if random and velocity[0] <= previous.get(pedal, 0):
            raise ValueError("random takes require disjoint velocity ranges")
        for layer in band:
            info = inspect(layer.region["sample"])
            selector = pedal[1:] if macro is not None else (0, 127)
            _, curve = velocity_curve(layer.region, warnings)
            longest = max(longest, _part(parts, note, layer, info, slope, curve, selector))
        previous[pedal] = velocity[1]

    # Classic supports simultaneous zones. Its Trigger envelope plays through note-off.
    trigger = mode == "one_shot"
    attack = _envelope_ms(float(region.get("ampeg_attack", 0)), "attack", warnings)
    release = _envelope_ms(float(region.get("ampeg_release", .005)), "release", warnings)
    decay = _envelope_ms(longest, "one-shot decay", warnings) if trigger else 1
    # Repeated hits may ring together unless the pad belongs to a choke group.
    _fields(ET.SubElement(device, "Globals"), IsSimpler=not multi, PlaybackMode=0,
            LegacyMode=False, RetriggerMode=False)
    amp = ET.SubElement(device, "VolumeAndPan")
    _manual(amp, Volume=(70 - 127) * slope, VolumeVelScale=slope / .4)
    _manual(ET.SubElement(amp, "Envelope"), LoopMode=4 if trigger else 0,
            AttackTime=max(.1, attack), DecayTime=max(1, decay),
            SustainLevel=1, ReleaseTime=max(1, release))


def _bind(device, control, index, default=0):
    param = ET.SubElement(device, control)
    _fields(ET.SubElement(param, "KeyMidi"), PersistentKeyString="", IsNote=False, Channel=16,
            NoteOrController=index, LowerRangeNote=-1, UpperRangeNote=-1, ControllerMapMode=0)
    _fields(param, Manual=default)
    _fields(ET.SubElement(param, "MidiControllerRange"), Min=0, Max=127)


def _chain(branches, name, low, high):
    branch = ET.SubElement(branches, "InstrumentBranchPreset", Id=str(len(branches)))
    _fields(branch, Name=name)
    devices = ET.SubElement(branch, "DevicePresets")
    _mixer(branch)
    zones = ET.SubElement(branch, "ZoneSettings")
    for owner, key, a, b in ((branch, "BranchSelectorRange", low, high),
                             (zones, "KeyRange", 0, 127), (zones, "VelocityRange", 1, 127)):
        _fields(ET.SubElement(owner, key), Min=a, Max=b, CrossfadeMin=a, CrossfadeMax=b)
    return devices


def _group(devices, name):
    rack = ET.SubElement(devices, "GroupDevicePreset", Id=str(len(devices)))
    inst = _device(rack, "InstrumentGroupDevice")
    _fields(inst, UserName=name)
    branches = ET.SubElement(rack, "BranchPresets")
    ET.SubElement(rack, "ReturnBranchPresets")
    return inst, branches


def _pass_macros(inst, macros):
    for index, default in macros.values():
        _bind(inst, f"MacroControls.{index}", index, default)


def _pad(branch, note, layers, label, choke, macros, switches, inspect, warnings):
    first = layers[0].region
    name = (label or first.get("master_label") or first.get("global_label") or first.get("group_label")
            or first.get("region_label") or first["sample"].stem)
    _fields(branch, Name=name)
    devices = ET.SubElement(branch, "DevicePresets")
    _mixer(branch)
    _fields(ET.SubElement(branch, "ZoneSettings"), ReceivingNote=128 - note, SendingNote=60, ChokeGroup=choke)
    scoped = defaultdict(list)
    for layer in layers:
        scoped[layer.region.get("sw_last")].append(layer)
    if set(scoped) == {None}:
        _articulation(devices, note, name, layers, macros, inspect, warnings)
        return
    states, default = switches
    inst, branches = _group(devices, name)
    _pass_macros(inst, macros)
    index = len(macros)
    _bind(inst, f"MacroControls.{index}", index, default)
    _bind(inst, "ChainSelector", index, default)
    for key, group in scoped.items():
        title, low, high = states[int(key)] if key is not None else ("All articulations", 0, 127)
        _articulation(_chain(branches, title, low, high), note, title, group, macros, inspect, warnings)


def _articulation(devices, note, name, layers, macros, inspect, warnings):
    attack = [layer for layer in layers if layer.region.get("trigger") != "release_key"]
    release = [layer for layer in layers if layer.region.get("trigger") == "release_key"]
    if not release:
        _voices(devices, note, name, attack, macros, inspect, warnings)
        return
    if attack:
        inst, branches = _group(devices, name)
        _pass_macros(inst, macros)
        _voices(_chain(branches, "Attack", 0, 127), note, name, attack, macros, inspect, warnings)
        devices = _chain(branches, "Key Release", 0, 127)
    # sfizz uses the strike velocity at key-up; the one-shot ignores its generated note length.
    length = _preset(devices, "MidiNoteLength")
    _manual(length, Mode=True, Latch=False, SyncState=False, TimeLength=10, Gate=100,
            Balance=0, DecayTime=60000, DecayKeyScale=0)
    _voices(devices, note, name, release, macros, inspect, warnings)


def _voices(devices, note, name, layers, macros, inspect, warnings):
    keys = takes(layers, warnings)
    if keys:
        _random_device(devices, len(keys))
        layers = [replace(layer, play_key=keys[layer.chance]) for layer in layers]

    pedals = {layer.pedal[0] for layer in layers} - {None}
    if len(pedals) > 1:
        raise ValueError("one pedal controller per pad is supported")
    groups = defaultdict(list)
    copies = Counter()
    for layer in layers:
        voice = layer.pedal, layer.voice
        # Each microphone needs its own complete cycle, even on a shared output.
        if layer.length > 1:
            slot = voice, layer.velocity, layer.position
            voice = voice, copies[slot]
            copies[slot] += 1
        groups[voice].append(layer)

    # Use one native selector when all ranges use the same voice and no parallel cycles.
    if (pedals and len(layers) > 1 and all(layer.pedal[0] for layer in layers)
            and len({layer.voice for layer in layers}) == 1 and max(copies.values(), default=0) <= 1):
        _player(devices, note, name, layers, inspect, warnings, macros[pedals.pop()][0])
    elif len(groups) == 1 and not pedals:
        _player(devices, note, name, layers, inspect, warnings)
    else:
        inst, branches = _group(devices, name)
        if pedals:
            cc = pedals.pop()
            index, default = macros[cc]
            _fields(inst, **{"MacroDisplayNames.0": f"CC{cc}"})
            _bind(inst, "MacroControls.0", index, default)
            _bind(inst, "ChainSelector", 0, default)
        for group in groups.values():
            cc, low, high = group[0].pedal
            title = f"Output {group[0].output}"
            if cc:
                title += f" CC{cc} {low}-{high}"
            _player(_chain(branches, title, low, high), note, title, group, inspect, warnings)


def write_drum_rack(sfz, output, *, asset_root=None):
    """Write a new .adg referencing local samples and return conversion warnings."""
    output = Path(output)
    if output.suffix.lower() != ".adg":
        raise ValueError("Drum Rack output must end in .adg")
    pads, labels, chokes, macros, switches, warnings = drum_map(sfz, asset_root)
    root = ET.Element("Ableton", MajorVersion="5", MinorVersion="12.0_12402", SchemaChangeCount="5",
                      Creator="Ableton2DawDreamer")
    rack = ET.SubElement(root, "GroupDevicePreset")
    drum = _device(rack, "DrumGroupDevice")
    _fields(drum, UserName=output.stem)
    states, default = switches
    if macros or states:
        _fields(drum, NumVisibleMacroControls=len(macros) + bool(states), AreMacroControlsVisible=True)
        for cc, (index, start) in macros.items():
            _manual(drum, **{f"MacroControls.{index}": start})
            _fields(drum, **{f"MacroDisplayNames.{index}": f"Hi-hat CC{cc}", f"MacroDefaults.{index}": start})
            warnings.add(f"map CC{cc} to rack macro {index + 1} in Live for pedal control")
        if states:
            index = len(macros)
            _manual(drum, **{f"MacroControls.{index}": default})
            _fields(drum, **{f"MacroDisplayNames.{index}": "Articulation", f"MacroDefaults.{index}": default})
    branches = ET.SubElement(rack, "BranchPresets")
    inspect = cache(sample_info)
    for note in sorted(pads):
        branch = ET.SubElement(branches, "DrumBranchPreset", Id=str(len(branches)))
        try:
            _pad(branch, note, pads[note], labels.get(note), chokes[note], macros, switches, inspect, warnings)
        except ValueError as error:
            raise ValueError(f"Drum Rack note {note}: {error}") from error
    ET.SubElement(rack, "ReturnBranchPresets")
    ET.indent(root)
    data = gzip.compress(ET.tostring(root, encoding="utf-8", xml_declaration=True), mtime=0)
    with output.open("xb") as file:
        file.write(data)
    return sorted(warnings)
