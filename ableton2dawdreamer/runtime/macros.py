"""Resolve rack controls for one offline render, from outer racks inward."""

from bisect import bisect_right
from copy import deepcopy
from itertools import pairwise
import math

from . import parameters


def _interpolate(tag, key, low, high, fraction):
    if fraction == 0 or low == high:
        return low
    if fraction == 1:
        return high

    def travel(scale):
        return (1-fraction)*scale(low) + fraction*scale(high)

    if (tag == "MixerDevice" and key == "level") or (tag in ("Compressor2", "Gate") and key == "threshold"):
        return 10**(parameters.mixer_db(travel(parameters.mixer_travel))/20)
    if tag == "StereoGain" and key == "width":
        return travel(math.sqrt)**2
    if tag == "StereoGain" and key == "level":
        return parameters.utility_gain(travel(parameters.utility_travel))
    if low > 0 and high > 0 and parameters.logarithmic(tag, key):
        return low * (high/low)**fraction
    return low + fraction*(high-low)


def _steps(points, boundaries, state):
    """Insert discrete changes at threshold crossings, including on curved ramps."""
    result = []

    def emit(time, value):
        setting = state(value)
        if not result or result[-1][1] != setting:
            result.append([time, setting])

    emit(*points[0][:2])
    for (start, a, *shape), (end, b, *_) in pairwise(points):
        if start < end and a != b:
            for boundary in sorted(boundaries, reverse=a > b):
                fraction = (boundary-a)/(b-a)
                if 0 <= fraction < 1:
                    if shape:
                        x1, y1, x2, y2 = shape[0]
                        fraction = parameters.bezier_fraction(fraction, (y1, x1, y2, x2))
                    emit(start + (end-start)*fraction, math.nextafter(boundary, b))
        emit(end, b)
    return result


def mapped(link, key, points):
    low, high = link["range"]
    if link.get("switch"):
        return _steps(points, (low, high), lambda x: int(parameters.in_range(x, (low, high))))
    values = [[time, _interpolate(link["device"], key, low, high, v/127), *shape]
              for time, v, *shape in points]
    if link.get("enum"):
        edges = [i+.5 for i in range(min(low, high), max(low, high))]
        return _steps(values, edges, lambda x: min(low, high) + bisect_right(edges, x))
    return values


def normalize(tag, key, points):
    if tag == "UltraAnalog":
        scale = parameters.ANALOG_SCALES.get(key.rstrip("1234"))
        if scale:
            for point in points:
                point[1] = scale[0](point[1])
    if tag == "StereoGain" and key == "ms_balance":
        for point in points:
            point[1] = max(0, point[1])
    divisor = parameters.DIVISORS.get(tag, {}).get(key)
    if divisor:
        for point in points:
            point[1] /= divisor


def _variation(rack, choice):
    if choice is None:
        return {}
    snapshots = rack.get("variations", [])
    if type(choice) is int and 1 <= choice <= len(snapshots):
        return snapshots[choice-1]["values"]
    matches = [v for v in snapshots if v["name"] == choice]
    if len(matches) != 1:
        raise ValueError(f'{rack["rack_id"]}: unknown or ambiguous macro variation {choice!r}')
    return matches[0]["values"]


def _assign(target, signals, tempo):
    for key, link in target.get("macro_links", {}).items():
        points = signals[link["macro"]]
        if key == "activator":
            target.update(activator=points, activator_range=link["range"])
            continue
        lane = mapped(link, key, points)
        if key == "selector" and "chains" in target:
            if len(lane) == 1:
                target.pop("selector_lane", None)
                target["selector"] = lane[0][1]
            else:
                target["selector_lane"] = lane
            continue
        if link["device"] in ("Delay", "FilterDelay"):
            for point in lane:
                if key.startswith("sync_division"):
                    point[1] = min(10000, parameters.division_ms(tempo, point[1]))
                elif link["device"] == "FilterDelay" and key.startswith("sync_offset"):
                    point[1] = max(-1/3, point[1])
        normalize(link["device"], key, lane)
        controls = target.get("controls", target)
        # Operator builds oscillator ratios from the tuning lanes at compile time.
        if len(lane) == 1 and key in controls and key not in target.get("automation", {}):
            controls[key] = lane[0][1]
            target.get("automation", {}).pop(key, None)
        else:
            target.setdefault("automation", {})[key] = lane


def prepare(song):
    """Expand the saved rack settings without modifying the arrangement."""
    def knobs(rack, parent):
        recall = _variation(rack, rack.get("variation"))
        signals = {}
        for slot, knob in rack["macros"].items():
            address = f'{rack["rack_id"]}/{slot}'
            if link := knob.get("link"):
                points = mapped(link, slot, parent[link["macro"]])
            elif slot in recall:
                points = [[0, recall[slot]]]
            else:
                points = knob.get("automation") or [[0, knob["value"]]]
            if any(not 0 <= p[1] <= 127 for p in points):
                raise ValueError(f"{address}: macro value outside 0–127")
            if knob.get("unsupported") and any(p[1] != knob["saved_value"] for p in points):
                raise ValueError(f'{address}: unsupported mapped controls {knob["unsupported"]}')
            signals[slot] = points
        return signals

    def visit(strip, signals):
        _assign(strip, signals, song["tempo"])
        for device in [*strip.get("midi", ()), strip.get("instrument", {}), *strip["effects"]]:
            local = knobs(device, signals) if "macros" in device else signals
            _assign(device, local, song["tempo"])
            for chain in device.get("chains", []) + device.get("returns", []):
                visit(chain, local)

    def strips():
        return [*song["tracks"], *song["returns"], song["main"]]

    if any("chains" in device for strip in strips()
           for device in [strip.get("instrument", {}), *strip["effects"]]):
        song = deepcopy(song)
        for strip in strips():
            visit(strip, {})
    return song
