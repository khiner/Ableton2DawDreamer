"""Read and edit gzipped Live Set XML used by regression tests."""
import gzip
import xml.etree.ElementTree as ET

from tests import FIXTURES

def read(path):
    return ET.fromstring(gzip.decompress(path.read_bytes()))


def set_value(parent, path, value):
    node = parent.find(path)
    if node is None:
        raise ValueError(f"{parent.tag} lacks {path}")
    manual = node.find("Manual")
    (node if manual is None else manual).set("Value", str(value).lower() if isinstance(value, bool) else str(value))


def save(root, path):
    for element in root.iter():
        for key, value in element.attrib.items():
            if any(prefix in value for prefix in ("/Users/", "/Volumes/", "/private/tmp/", "/tmp/")):
                element.set(key, "")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(ET.tostring(root, encoding="utf-8", xml_declaration=True), mtime=0))


def field(owner, path, value):
    for name in path.split("/"):
        child = owner.find(name)
        owner = child if child is not None else ET.SubElement(owner, name)
    owner.set("Value", str(value).lower() if isinstance(value, bool) else str(value))
    return owner


def insert(track, tag, settings):
    devices = track.find("DeviceChain/DeviceChain/Devices")
    node = saved_device(tag, settings)
    node.set("Id", str(800 + len(devices)))
    devices.append(node)
    return node


def _events(node, target, event, points):
    field(node, "EnvelopeTarget/PointeeId", target)
    events = ET.SubElement(ET.SubElement(node, "Automation"), "Events")
    for beat, value in points:
        ET.SubElement(events, event, Time=str(beat), Value=str(value).lower())
    return events


def clip_envelope(clip, target, points, *, loop=None):
    env = ET.SubElement(clip.find("Envelopes/Envelopes"), "ClipEnvelope", Id=str(target))
    events = _events(env, target, "FloatEvent", points)
    if loop:
        timing = ET.SubElement(ET.SubElement(ET.SubElement(env, "LoopSlot"), "Value"), "Loop")
        for key, v in zip(("LoopStart", "LoopEnd", "StartRelative"), loop, strict=True):
            field(timing, key, v)
        field(timing, "LoopOn", True)
    return events


def envelope(track, device, path, target, event, points):
    ET.SubElement(device.find(path), "AutomationTarget", Id=str(target))
    envelopes = track.find("AutomationEnvelopes/Envelopes")
    node = ET.SubElement(envelopes, "AutomationEnvelope", Id=str(target))
    _events(node, target, event, points)


def saved_device(tag, settings, *, manual=False, **properties):
    node = ET.Element(tag, Id="0")
    for name, value in settings.items():
        field(node, name + "/Manual" if manual else name, value)
    for name, value in properties.items():
        field(node, name, value)
    return node


def rack(*paths):
    group = saved_device("AudioEffectGroupDevice", dict(On=True, ChainSelector=0))
    branches = ET.SubElement(group, "Branches")
    for i, (level, effects) in enumerate(paths):
        branch = ET.SubElement(branches, "AudioEffectBranch", Id=str(i))
        for key, value in dict(Volume=level, Panorama=0, Speaker=True).items():
            field(branch, "MixerDevice/"+key, value)
        for key in ("Min", "CrossfadeMin", "CrossfadeMax", "Max"):
            field(branch, "BranchSelectorRange/"+key, 0)
        field(branch, "DeviceChain/AudioToAudioDeviceChain/Devices", "").extend(effects)
    return group


def signal_set(beats, **settings):
    """Use one unwarped stereo clip in a copy of the audio fixture."""
    tree = read(FIXTURES / "sets/Arrangement Audio Holdout.als")
    track = tree.find("LiveSet/Tracks/AudioTrack")
    events = track.find("DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
    clip = events[0]
    events[:] = [clip]
    clip.set("Time", "0")
    for key, value in ({"CurrentStart": 0, "CurrentEnd": beats, "Loop/LoopStart": 0,
                        "SampleVolume": 1, "Fades/FadeInLength": 0, "Fades/FadeOutLength": 0,
                        "SampleRef/FileRef/RelativePath": "Signal.wav"} | settings).items():
        set_value(clip, key, value)
    return tree
