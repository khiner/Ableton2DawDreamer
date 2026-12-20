"""Route notes and scale velocities across rack and sample zones."""
import math

from .parameters import envelope_value, in_range


def zone_gain(zone, position, *, selector=False):
    lo, left, right, hi = zone
    if not selector and not lo <= position <= hi:
        return 0
    # Live includes the edge note in the fade, even at the quiet end.
    return min(1, (position-lo+1)/(left-lo+1), (hi-position+1)/(hi-right+1))


def selector_gain(rack, chain):
    if "selector" not in chain or "selector_lane" in rack:
        return 1
    return math.prod(selector_levels(rack, chain["selector"], rack["selector"]))


def selector_levels(rack, zone, position):
    """Route the input over the zone. Only a fade edge also attenuates tails."""
    if rack.get("quantize_selector"):
        position = math.floor(position + .5)
    lo, left, right, hi = zone
    entry = min(1, hi + 1 - position) if lo <= position < hi + 1 else 0
    if not entry:
        spill = left == lo if position < lo else right == hi
        return 0, float(spill)
    amount = zone_gain(zone, position, selector=True)
    return entry, math.sin(math.pi/2 * amount)


def route(rack, chain, notes):
    if "receive" in chain:
        key = chain["receive"]
        if key is None:  # All Notes passes through the original pitch.
            return notes
        return [(chain["play"], *note[1:]) for note in notes if note[0] == key]
    result = []
    lane = rack.get("selector_lane")
    midi_only = rack.get("type") == "midi_rack"
    for pitch, velocity, start, *rest in notes:
        gain = zone_gain(chain["keys"], pitch) * zone_gain(chain["velocities"], velocity)
        if midi_only:
            if gate := chain.get("activator"):
                bounds = chain.get("activator_range")
                state = envelope_value(gate, start, stepped=not bounds)
                if not (in_range(state, bounds) if bounds else state):
                    continue
            selector = envelope_value(lane, start) if lane else rack["selector"]
            if rack.get("quantize_selector"):
                selector = math.floor(selector + .5)
            gain *= zone_gain(chain["selector"], selector)
        elif lane and not selector_levels(rack, chain["selector"], envelope_value(lane, start))[0]:
            continue
        if gain:
            result.append((pitch, max(1, gain * velocity), start, *rest))
    return result
