"""Expand Live rack macros into ordinary settings and Arrangement envelopes."""

from collections import defaultdict

from . import midi_devices
from .live_xml import integer, number, value
from .racks import RACKS
from .runtime.macros import mapped, normalize


MACROS = tuple(f"MacroControls.{i}" for i in range(16))


def fields(tag):
    controls = {name: name for name in MACROS}
    if tag == "MidiEffectGroupDevice":
        controls["On"] = ("active", "BoolEvent")
    if tag != "DrumGroupDevice":
        controls["ChainSelector"] = "selector"
    return controls


class Automation(dict):
    """Device envelopes and their rack sources, keyed by XML element during import."""

    def __init__(self):
        super().__init__()
        self.links = defaultdict(dict)
        self.groups = {}


def _knob(rack, index, points, link):
    name = MACROS[index]
    knob = dict(name=value(rack, f"MacroDisplayNames.{index}", "") or f"Macro {index+1}",
                value=number(rack, name, 0, 127))
    if link:
        knob["link"] = link
    elif points:
        knob["automation"] = points
    node = rack.find(name)
    channel = int(value(node, "KeyMidi/Channel", "-1"))
    if (0 <= channel < 16 and value(node, "KeyMidi/IsNote", "false") == "false"
            and value(node, "KeyMidi/ControllerMapMode", "0") == "0"):
        knob["cc"] = dict(channel=channel+1, number=integer(node, "KeyMidi/NoteOrController", 127),
                          range=[float(value(node, "MidiControllerRange/Min", "0")),
                                 float(value(node, "MidiControllerRange/Max", "127"))])
    return knob


def _variations(rack, knobs):
    for i, snap in enumerate(rack.findall("MacroVariations/MacroSnapshots/MacroSnapshot"), 1):
        values = {slot: number(snap, f"MacroValues.{int(slot)-1}", 0, 127) for slot in knobs
                  if value(snap, f"MacroHasValue.{int(slot)-1}", "false") == "true"}
        yield dict(name=value(snap, "SnapshotName", "") or f"Variation {i}", values=values)


def resolve(rack, fields, lanes):
    """Keep editable links alongside the initial expansion consumed by device parsers."""
    sources = lanes.pop(rack, {})
    for key in ("selector", "active"):
        if points := sources.pop(key, None):
            lanes.setdefault(rack, {})[key] = points
    knobs = {str(i+1): _knob(rack, i, sources.get(name), lanes.links[rack].pop(name, None))
             for i, name in enumerate(MACROS) if rack.find(name) is not None}
    if knobs:
        group = lanes.groups[rack] = dict(macros=knobs)
        if snapshots := list(_variations(rack, knobs)):
            group["variations"] = snapshots

    def bind(node):
        # Channel 16 is the internal macro bus. Channels 0..15 are external MIDI.
        if value(node, "KeyMidi/Channel", "") != "16":
            return
        index = integer(node, "KeyMidi/NoteOrController", 15)
        name, slot = MACROS[index], str(index+1)
        if slot not in knobs:
            raise ValueError(f"missing {rack.tag}/{name}")
        knob = knobs[slot]
        if node not in fields:
            if name in sources:
                raise ValueError(f"{rack.tag}/{name}: unsupported automated mapping to {node.tag}")
            knob.setdefault("unsupported", []).append(node.tag)
            knob["saved_value"] = knob["value"]
            return
        owner, key, event = fields[node]
        if key in lanes.get(owner, {}):
            raise ValueError(f"duplicate automation for {owner.tag}/{key}")
        points = sources.get(name, [[0, knob["value"]]])
        if any(not 0 <= point[1] <= 127 for point in points):
            raise ValueError(f"invalid {rack.tag}/{name} value")
        link = lanes.links[owner][key] = dict(macro=slot, device=owner.tag)
        edges = ("Min", "Max")
        if event == "BoolEvent":
            link["switch"] = True
            link["range"] = [integer(node, f"MidiCCOnOffThresholds/{edge}", 127) for edge in edges]
        elif event == "EnumEvent":
            link["enum"] = True
            link["range"] = [integer(node, f"MidiControllerRange/{edge}", 127) for edge in edges]
        else:
            link["range"] = [number(node, f"MidiControllerRange/{edge}") for edge in edges]
        lane = mapped(link, key, points)
        midi = owner.tag in midi_devices.TYPES or midi_devices.is_stock_note_echo(owner)
        if name not in sources and not midi:
            setting = lane[0][1]
            if event == "BoolEvent":
                setting = str(bool(setting)).lower()
            manual = node.find("Manual")
            (manual if manual is not None else node).set("Value", str(setting))
        if key == "activator":
            # Keep muted chains available and sample the continuous knob before testing thresholds.
            lanes.setdefault(owner, {}).update(activator=points, activator_range=link["range"])
        elif midi or name in sources or key in ("active", "bass_mono") or owner.tag in (
                "FilterDelay", "Operator", "OriginalSimpler", "MultiSampler", "DrumCell", "Drift", "Eq8", "Reverb",
                "Saturator", "Shifter", "Delay", "AutoFilter2", "Chorus2", "PhaserNew", "Gate", "Compressor2"):
            lanes.setdefault(owner, {})[key] = lane

    def visit(node):
        if node.tag in RACKS:
            for child in node:
                if child.tag in MACROS or child.tag == "On":
                    bind(child)
            resolve(node, fields, lanes)
            return
        for child in node:
            if child.tag == "KeyMidi":
                bind(node)
            else:
                visit(child)

    for child in rack:
        if child.tag in ("Branches", "ReturnBranches", "ChainSelector"):
            visit(child)
