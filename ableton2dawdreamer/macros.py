"""Expand Live rack macros into ordinary settings and Arrangement envelopes."""

from itertools import pairwise
import math

from .live_xml import integer, number, value
from .racks import RACKS
from .runtime import parameters


MACROS = tuple(f"MacroControls.{i}" for i in range(16))


def fields(tag):
    controls = {name: name for name in MACROS}
    if tag != "DrumGroupDevice":
        controls["ChainSelector"] = "selector"
    return controls


def _interpolate(tag, key, low, high, fraction):
    if fraction == 0 or low == high:
        return low
    if fraction == 1:
        return high

    def travel(scale):
        return (1-fraction)*scale(low) + fraction*scale(high)

    if tag == "MixerDevice" and key == "level":
        return 10**(parameters.mixer_db(travel(parameters.mixer_travel))/20)
    if tag == "StereoGain" and key == "level":
        return parameters.utility_gain(travel(parameters.utility_travel))
    if low > 0 and high > 0 and parameters.logarithmic(tag, key):
        return low * (high/low)**fraction
    return low + fraction*(high-low)


def _switch(points, bounds):
    """Insert a switch event at each crossing, including on curved ramps."""
    result = []

    def emit(time, value):
        state = int(parameters.in_range(value, bounds))
        if not result or result[-1][1] != state:
            result.append([time, state])

    emit(*points[0][:2])
    for (start, a, *shape), (end, b, *_) in pairwise(points):
        if start < end and a != b:
            for boundary in sorted(bounds, reverse=a > b):
                fraction = (boundary-a)/(b-a)
                if 0 <= fraction < 1:
                    if shape:
                        x1, y1, x2, y2 = shape[0]
                        fraction = parameters.bezier_fraction(fraction, (y1, x1, y2, x2))
                    emit(start + (end-start)*fraction, math.nextafter(boundary, b))
        emit(end, b)
    return result


def resolve(rack, fields, lanes):
    """Resolve a rack's destinations before following its child racks."""
    sources = lanes.pop(rack, {})
    if selector := sources.pop("selector", None):
        lanes[rack] = {"selector": selector}

    def bind(node):
        # Channel 16 is the internal macro bus. Channels 0..15 are external MIDI.
        if value(node, "KeyMidi/Channel", "") != "16":
            return
        name = MACROS[integer(node, "KeyMidi/NoteOrController", 15)]
        automated = name in sources
        if node not in fields:
            if automated:
                raise ValueError(f"{rack.tag}/{name}: unsupported automated mapping to {node.tag}")
            return
        owner, key, event = fields[node]
        if key in lanes.get(owner, {}):
            raise ValueError(f"duplicate automation for {owner.tag}/{key}")
        points = sources[name] if automated else [[0, number(rack, name, 0, 127)]]
        if any(not 0 <= point[1] <= 127 for point in points):
            raise ValueError(f"invalid {rack.tag}/{name} value")
        if event == "BoolEvent":
            bounds = [integer(node, f"MidiCCOnOffThresholds/{edge}", 127) for edge in ("Min", "Max")]
            if key == "activator" and automated:
                # The chain samples the continuous macro before testing its thresholds.
                lanes.setdefault(owner, {}).update(activator=points, activator_range=bounds)
                return
            mapped = _switch(points, bounds)
        else:
            low, high = (number(node, f"MidiControllerRange/{edge}") for edge in ("Min", "Max"))
            if event == "EnumEvent" and automated:
                raise ValueError(f"{rack.tag}/{name}: unsupported enum mapping to {node.tag}")
            mapped = [[time, _interpolate(owner.tag, key, low, high, v/127), *shape]
                      for time, v, *shape in points]
        if automated:
            lanes.setdefault(owner, {})[key] = mapped
        else:
            setting = mapped[0][1]
            if event == "BoolEvent":
                setting = str(bool(setting)).lower()
            elif event == "EnumEvent":
                setting = round(setting)
            manual = node.find("Manual")
            (manual if manual is not None else node).set("Value", str(setting))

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
