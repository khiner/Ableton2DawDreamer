"""Build a native Live 12 Drum Rack preset from a sample-based SFZ map."""

from collections import defaultdict
from functools import cache
import gzip
from itertools import groupby
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from .runtime.sfz_files import read_sfz
from .sample_assets import sample_info


_REGION = set("""
    sample lokey hikey pitch_keycenter pitch_keytrack transpose tune offset end
    lovel hivel xfin_lovel xfin_hivel xfout_lovel xfout_hivel xf_velcurve
    volume amplitude pan amp_veltrack loop_mode ampeg_attack ampeg_release
    seq_length seq_position group off_by off_mode trigger output group_label region_label
""".split())


def _key(value):
    match = re.fullmatch(r"([A-Ga-g])([#b]?)(-?[0-9]+)", value)
    if match:
        letter, accidental, octave = match.groups()
        note = (int(octave) + 1) * 12 + "C D EF G A B".index(letter.upper())
        note += {"#": 1, "b": -1, "": 0}[accidental]
    else:
        note = int(value)
    if not 0 <= note <= 127:
        raise ValueError(f"invalid MIDI key {value}")
    return note


def _number(region, name, default, low, high):
    value = float(region.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be in {low}..{high}")
    return value


def _velocity(region):
    def velocity(name, default, minimum=0):
        value = int(region.get(name, default))
        if not minimum <= value <= 127:
            raise ValueError(f"invalid {name}={value}")
        return max(1, value)  # MIDI velocity zero is note-off.

    low, high = velocity("lovel", 1), velocity("hivel", 127, 1)
    for prefix in ("xfin_", "xfout_"):
        if (prefix + "lovel" in region) != (prefix + "hivel" in region):
            raise ValueError("velocity crossfades need both lovel and hivel endpoints")
    # Simpler ties each fade's outside edge to the edge of its zone.
    left, fade_in = velocity("xfin_lovel", low), velocity("xfin_hivel", low)
    fade_out, right = velocity("xfout_lovel", high), velocity("xfout_hivel", high, 1)
    if not low <= left <= fade_in <= fade_out <= right <= high:
        raise ValueError("invalid, clipped or overlapping velocity fades")
    return left, right, fade_in, fade_out


def _pads(blocks):
    pads = defaultdict(list)
    labels = {}
    for header, region in blocks:
        if header == "control":
            for name, text in region.items():
                if name.startswith("label_key"):
                    labels[_key(name.removeprefix("label_key"))] = text
                elif name not in ("default_path", "image", "image_controls"):
                    raise ValueError(f"unsupported drum rack control {name}")
            continue
        if header != "region":
            raise ValueError(f"unsupported drum rack header <{header}>")
        if unknown := region.keys() - _REGION:
            raise ValueError(f"unsupported drum rack opcode {min(unknown)}")
        if not isinstance(region["sample"], Path):
            raise ValueError(f"Drum Rack requires sample files, got {region['sample']}")
        if region.get("trigger", "attack") != "attack":
            raise ValueError("Drum Rack requires trigger=attack")
        if not {"lokey", "hikey"} <= region.keys():
            raise ValueError("drum regions need key or both lokey and hikey")
        first, last = _key(region["lokey"]), _key(region["hikey"])
        if first > last:
            raise ValueError("lokey exceeds hikey")
        velocity = _velocity(region)
        for note in range(first, last + 1):
            pads[note].append((velocity, int(region.get("seq_position", 1)), region))
    return pads, labels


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


def _part(parts, note, velocity, region, info):
    path = region["sample"]
    start, end = int(region.get("offset", 0)), int(region.get("end", info.frames - 1))
    if not 0 <= start <= end < info.frames:
        raise ValueError(f"invalid offset/end for {path.name}")
    # Every pad sends middle C. Put the SFZ pitch at the receiving key into the zone.
    root = _key(region.get("pitch_keycenter", "60"))
    track = _number(region, "pitch_keytrack", 100, -1200, 1200)
    cents = (note - root) * track + int(region.get("transpose", 0)) * 100
    cents += _number(region, "tune", 0, -100, 100)
    semitones = round(cents / 100)
    if not 0 <= 60 - semitones <= 127:
        raise ValueError(f"pitch outside Simpler root key range for {path.name}")
    volume = 10 ** (_number(region, "volume", 0, -144, 24) / 20)
    volume *= _number(region, "amplitude", 100, 0, 100) / 100
    part = ET.SubElement(parts, "MultiSamplePart", Id=str(len(parts)))
    _fields(part, Name=region.get("region_label", path.stem), IsActive=True,
            RootKey=60 - semitones, Detune=cents - semitones * 100, TuneScale=100,
            Panorama=_number(region, "pan", 0, -100, 100) / 100, Volume=volume,
            SampleStart=start, SampleEnd=end)
    full = (0, 127, 0, 127)
    for name, (low, high, left, right) in (("KeyRange", full), ("VelocityRange", velocity),
                                           ("SelectorRange", full)):
        _fields(ET.SubElement(part, name), Min=low, Max=high, CrossfadeMin=left, CrossfadeMax=right)
    sample = ET.SubElement(part, "SampleRef")
    _fields(ET.SubElement(sample, "FileRef"), RelativePathType=1, Path=path, Type=2)
    _fields(sample, DefaultDuration=info.frames, DefaultSampleRate=info.samplerate)
    _fields(ET.SubElement(part, "SampleWarpProperties"), IsWarped=False)
    return (end - start + 1) / info.samplerate * 2 ** (-cents / 1200)


def _pad(branch, note, layers, label, chokes, inspect):
    def shared(name, default):
        values = {type(default)(region.get(name, default)) for _, _, region in layers}
        if len(values) != 1:
            raise ValueError(f"all layers must share {name}")
        return values.pop()

    group, off = shared("group", 0), shared("off_by", 0)
    if off and (off != group or off < 0 or shared("off_mode", "fast") != "fast"):
        raise ValueError("choking requires matching group and off_by with fast release")
    choke = chokes.setdefault(off, len(chokes) + 1) if off else 0
    if choke > 16:
        raise ValueError("Live supports at most 16 choke groups")
    layers.sort(key=lambda layer: layer[:2])
    first = layers[0][2]
    name = label or first.get("group_label") or first.get("region_label") or first["sample"].stem
    _fields(branch, Name=name)
    devices = ET.SubElement(branch, "DevicePresets")
    simpler = _device(ET.SubElement(devices, "AbletonDevicePreset", Id="0"), "OriginalSimpler")
    _fields(simpler, UserName=name)
    player = ET.SubElement(simpler, "Player")
    _manual(player, Snap=False)
    sample_map = ET.SubElement(player, "MultiSampleMap")
    parts = ET.SubElement(sample_map, "SampleParts")
    cycle = shared("seq_length", 1)
    curve = shared("xf_velcurve", "power")
    if curve not in ("power", "gain") or cycle < 1:
        raise ValueError("expected xf_velcurve=power or gain and a positive seq_length")
    _fields(sample_map, LayerCrossfade=int(curve == "power"), RoundRobin=cycle > 1,
            RoundRobinMode=0, RoundRobinResetPeriod=0)
    longest, previous = 0, 0
    for velocity, items in groupby(layers, key=lambda layer: layer[0]):
        positions = []
        for _, position, region in items:
            positions.append(position)
            longest = max(longest, _part(parts, note, velocity, region, inspect(region["sample"])))
        if cycle > 1:
            if velocity[0] <= previous or len(positions) != cycle or positions != list(range(1, cycle + 1)):
                raise ValueError("round robin needs a complete sequence per disjoint velocity range")
        elif any(position != 1 for position in positions):
            raise ValueError("seq_position requires seq_length")
        previous = velocity[1]

    # Classic supports simultaneous zones. Its Trigger envelope plays through note-off.
    mode = shared("loop_mode", "no_loop")
    if mode not in ("one_shot", "no_loop"):
        raise ValueError(f"unsupported loop_mode={mode}")
    trigger = mode == "one_shot"
    attack, release = shared("ampeg_attack", 0.), shared("ampeg_release", .005)
    if not 0 <= attack <= 60 or not 0 <= release <= 60 or (trigger and longest > 60):
        raise ValueError("envelope exceeds Simpler's 60-second stage limit")
    _fields(ET.SubElement(simpler, "Globals"), IsSimpler=True, PlaybackMode=0, LegacyMode=False)
    amp = ET.SubElement(simpler, "VolumeAndPan")
    # sfizz uses a power law, Simpler a dB slope. Match at velocities 64 and 127.
    tracking = shared("amp_veltrack", 100.)
    if not 0 <= tracking <= 100:
        raise ValueError("amp_veltrack must be in 0..100")
    slope = 40 * math.log10(127 / 64) / (127 - 64) * tracking / 100
    _manual(amp, Volume=(70 - 127) * slope, VolumeVelScale=slope / .4)
    _manual(ET.SubElement(amp, "Envelope"), LoopMode=4 if trigger else 0,
            AttackTime=max(.1, attack * 1000), DecayTime=max(1, longest * 1000) if trigger else 1,
            SustainLevel=1, ReleaseTime=max(1, release * 1000))
    _device(ET.SubElement(ET.SubElement(branch, "MixerPreset"), "AbletonDevicePreset", Id="0"),
            "AudioBranchMixerDevice")
    _fields(ET.SubElement(branch, "ZoneSettings"), ReceivingNote=128 - note, SendingNote=60, ChokeGroup=choke)


def write_drum_rack(sfz, output, *, asset_root=None):
    """Write a new .adg referencing the original local samples."""
    output = Path(output)
    if output.suffix.lower() != ".adg":
        raise ValueError("Drum Rack output must end in .adg")
    _, blocks = read_sfz(sfz, asset_root)
    pads, labels = _pads(blocks)
    root = ET.Element("Ableton", MajorVersion="5", MinorVersion="12.0_12402", SchemaChangeCount="5",
                      Creator="Ableton2DawDreamer")
    rack = ET.SubElement(root, "GroupDevicePreset")
    _fields(_device(rack, "DrumGroupDevice"), UserName=output.stem)
    branches = ET.SubElement(rack, "BranchPresets")
    chokes, inspect = {}, cache(sample_info)
    for note in sorted(pads):
        branch = ET.SubElement(branches, "DrumBranchPreset", Id=str(len(branches)))
        try:
            _pad(branch, note, pads[note], labels.get(note), chokes, inspect)
        except ValueError as error:
            raise ValueError(f"Drum Rack note {note}: {error}") from error
    ET.SubElement(rack, "ReturnBranchPresets")
    ET.indent(root)
    data = gzip.compress(ET.tostring(root, encoding="utf-8", xml_declaration=True), mtime=0)
    with output.open("xb") as file:
        file.write(data)
