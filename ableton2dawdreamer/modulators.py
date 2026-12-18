"""Resolve stock Max modulator slots against Live object IDs across the Set."""

from collections import defaultdict
import json
import re

from .live_xml import flag, number, sidechain_track, value
from .runtime.macros import normalize
from .runtime.racks import strips


# The first mapping lives on the front panel. Seven more live in a nested patch.
AUDIO = {"LFO": (7, 23), "Shaper": (28, 62), "Envelope Follower": (1, 27)}
MIDI = {"Shaper MIDI": (28, 5), "Envelope MIDI": (17, 56), "Expression Control": None}


def stock_name(device):
    if device.tag not in ("MxDeviceAudioEffect", "MxDeviceMidiEffect"):
        return None
    ref = device.find("PatchSlot/Value/MxPatchRef/FileRef")
    if ref is None or value(ref, "RelativePathType", "") != "7" or value(ref, "Type", "") != "2":
        return None
    folder, devices = ("Audio", AUDIO) if device.tag == "MxDeviceAudioEffect" else ("MIDI", MIDI)
    path = value(ref, "RelativePath", "")
    for name in devices:
        directory = "Expression Control/Expression Control" if name == "Expression Control" else name
        if path == f"Devices/{folder} Effects/{directory}/Ableton Folder Info/{name}.amxd":
            return name


def _slots(name):
    if name == "Expression Control":
        return [f"obj-{i}" for i in (25, 44, 48, 54, 61)]
    first, group = (AUDIO if name in AUDIO else MIDI)[name]
    return [f"obj-{first}", *(f"obj-{group}::obj-{i}" for i in (1, 3, 4, 5, 6, 8, 9))]


def _curve(name, state):
    try:
        if name == "Shaper":
            raw = state["textedit"]
            if len(raw) == 1:
                raw = raw[0].split()
            width, domain = 3, 1000
        else:
            data = state["Shaper"]
            raw, width, domain = data[3:-1], 4, float(data[0])
        points = [[float(raw[i])/domain, float(raw[i+1]), float(raw[i+width-1])]
                  for i in range(0, len(raw), width)]
        if (len(points) >= 2 and all(0 <= x <= 1 and 0 <= y <= 1 and -1 <= bend <= 1 for x, y, bend in points)
                and all(a[0] <= b[0] for a, b in zip(points, points[1:]))):
            return points
    except (KeyError, IndexError, TypeError, ZeroDivisionError, ValueError):
        pass
    raise ValueError(f"invalid {name} curve")


# These are continuously sampled by the renderer. Other source controls use
# the saved setting; reject Arrangement envelopes for those during import.
AUTOMATABLE = {
    "LFO": {"Depth", "Offset", "Phase", "Freq Rate"},
    "Shaper": {"Depth", "Offset", "Phase", "Freq Rate", "Manual"},
    "Shaper MIDI": {"Depth", "Offset"},
    "Envelope MIDI": {"Amount"},
    "Envelope Follower": {"Gain", "Delay", "Mix"},
}


def _settings(device, name):
    blob = device.findtext("BlobSlot/Value/MxDBlob/Blob")
    state = json.loads(bytes.fromhex(blob).rstrip(b"\0")) if blob and blob.strip() else {}
    if not isinstance(state, dict):
        raise ValueError(f"invalid {name} saved state")
    controls = {key: data[0] for key, data in state.items()
                if isinstance(data, list) and len(data) == 1 and isinstance(data[0], (int, float))}
    for param in device.findall("ParameterList/ParameterList/*"):
        key = value(param, "Name")
        if key.startswith(("Map ", "Unmap ", "Grid Size", "Snap", "Mod Source")):
            continue
        if param.find("Timeable") is None:
            controls[key] = number(param, "Remoteable")
        else:
            controls[key] = number(param, "Timeable", float(value(param, "MinValue", "-inf")),
                                   float(value(param, "MaxValue", "inf")))
    # Stock racks can omit inactive controls.
    if name == "LFO":
        controls = {"Steps": 0, "WaveShape": 0, "x10": 0, **controls}
    elif name == "Shaper":
        controls.setdefault("Shape", 0)
    return controls, _curve(name, state) if name.startswith("Shaper") else None


def _targets(device, name):
    refs = {}
    for ref in device.findall("IdRefList/IdRefList/MxDIdRef"):
        target = value(ref, "LomId")
        if int(target) > 0:
            address = re.sub(r"\.\d+(?=::|$)", "", value(ref, "Name"))
            refs[address] = target
    slots = _slots(name)
    for address, target in refs.items():
        prefix = address.removesuffix("::obj-16::obj-5")
        if prefix == address:
            continue
        if prefix not in slots:
            raise ValueError(f"unknown {name} mapping slot {prefix}")
        slot = slots.index(prefix) + 1
        yield target, slot, refs.get(prefix + "::obj-10") == target


def _remote_keys(name, slot):
    # These are patch parameter names in display order, independent of the
    # object IDs above. Even Min and Max can use different suffixes.
    if name == "Expression Control":
        return f"Range Min {slot}", f"Range Max {slot}"
    if name == "Shaper MIDI":
        return f"TargetMin{slot+1}", f"TargetMax{slot+1}"
    low = high = (7, 6, 5, 4, 3, 2, 1, 11)
    if name == "Shaper":
        low = (14, 4, 3, 2, 1, 13, 12, 11)
        high = (12, 6, 5, 4, 3, 2, 1, 11)
    if name == "Envelope Follower":
        low = (5, 4, 13, 12, 3, 2, 1, 11)
    return f"TargetMin[{low[slot-1]}]", f"TargetMax[{high[slot-1]}]"


class Mappings:
    def __init__(self, devices, seed=0):
        self.sources = {}
        self.targets = defaultdict(list)
        for device in devices:
            name = stock_name(device)
            if not name or value(device, "On", "true") == "false":
                continue
            targets = list(_targets(device, name))
            if not targets:
                continue
            controls, curve = _settings(device, name)
            knobs = {k: v for k, v in controls.items() if not k.startswith(
                ("Modulation ", "Range ", "Target", "Mode", "mode", "Mod Source"))}
            source = dict(id=f"mod{len(self.sources)+1}", name=name, controls=knobs,
                          seed=(seed+len(self.sources)) % 2**64)
            if name == "Envelope Follower" and controls.get("Sidechain"):
                path = "Routables/InRoutings/MxDInRoutable[@Id='1']/Routable/Target"
                route = value(device, path, "AudioIn/None")
                tap = sidechain_track(route, "AudioIn", "PreFxOut", "PostFxOut", "TrackOut", "PostMixerOut")
                if not tap:
                    raise ValueError(f"unsupported Envelope Follower input {route}")
                source["sidechain"] = tap
            if name == "Expression Control":
                source["slots"] = [slot for _, slot, _ in targets]
            if curve:
                source["curve"] = curve
            self.sources[device] = source
            for target, slot, mod in targets:
                route = dict(source=source["id"], slot=slot)
                if mod:
                    route["amount"] = controls.get(f"Modulation Amount {slot}", 50)/100
                    route["unipolar"] = bool(controls.get(f"Modulation Polarity {slot}", 0))
                else:
                    low, high = _remote_keys(name, slot)
                    route["range"] = [controls.get(low, 0)/100, controls.get(high, 100)/100]
                self.targets[target].append(route)

    def check(self, song):
        active = {m["id"] for strip in strips(*song["tracks"], *song["returns"], song["main"])
                  for m in strip.get("modulators", ())}
        for source in self.sources.values():
            if source["id"] not in active:
                raise ValueError(f'{source["name"]} on an inactive or omitted strip')
            if tap := source.get("sidechain"):
                if not any(track["id"] == tap["track"] for track in song["tracks"]):
                    raise ValueError(f'missing Envelope Follower source {tap["track"]}')
        if self.targets:
            raise ValueError("unsupported or missing Modulator target LomId " + ", ".join(self.targets))

    def bind(self, fields, lanes, clips):
        lanes.modulation = defaultdict(dict)
        lanes.sources = self.sources
        lanes.has_controllers = False
        if not self.targets and not any(c.envelopes for c in clips):
            return
        local = defaultdict(list)
        targets = {target.get("Id"): node for node in fields
                   if (target := node.find("ModulationTarget")) is not None}
        for clip in clips:
            start, end = clip.bounds
            for target in targets.keys() & clip.envelopes.keys():
                lane = clip.envelopes.pop(target)
                if clip.node.tag == "AudioClip" and not flag(clip.node, "IsWarped"):
                    continue
                if "loop" not in lane:
                    lane.update(clip.loop)
                segments = local[targets[target]]
                if segments and start < segments[-1]["end"]:
                    raise ValueError("overlapping clip modulation envelopes")
                segments.append(dict(start=start, end=end, **lane))
            lanes.has_controllers |= bool(clip.envelopes)

        for node, (owner, key, event) in fields.items():
            routes = self.targets.pop(value(node, "LomId", "0"), [])
            if not routes and node not in local:
                continue
            if ((node in local and event != "FloatEvent") or owner.tag == "InstrumentImpulse"
                    or key in ("speaker", "activator", "active")
                    or (owner.tag in ("Delay", "FilterDelay") and key.startswith("sync_division"))):
                raise ValueError(f"unsupported modulation of {owner.tag}/{key}")
            if any("range" in r for r in routes) and (len(routes) > 1 or node in local):
                raise ValueError(f"conflicting Remote mappings to {owner.tag}/{key}")
            if event == "BoolEvent":
                bounds, base = [0, 1], float(value(node, "Manual") == "true")
            else:
                bounds = [number(node, f"MidiControllerRange/{end}") for end in ("Min", "Max")]
                base = number(node, "Manual")
            if not bounds[0] < bounds[1]:
                raise ValueError(f"invalid modulation range for {owner.tag}/{key}")
            points = [[0, x] for x in bounds]
            normalize(owner.tag, key, points)
            lanes.modulation[owner][key] = dict(device=owner.tag, bounds=[p[1] for p in points],
                                               discrete=event != "FloatEvent", routes=routes)
            if node in local:
                lanes.modulation[owner][key]["clips"] = local[node]
            # Advertise dynamic controls before the instrument and rack parsers specialize them.
            lanes.setdefault(owner, {}).setdefault(key, [[0, base]])
