"""Live knob travel, shared by macro mapping and Arrangement interpolation."""

import math


# The importer addresses XML tags and the renderer addresses DSP names.
LOG_CONTROLS = {
    name: keys
    for tag, kind, keys in (
        ("ChannelEq", "channel_eq", {"hz", "low", "mid", "high", "level"}),
        ("AutoFilter2", "auto_filter", {"hz"}),
        ("Resonator", "resonators", {"filter_hz"}),
        ("DrumBuss", "drum_buss", {"boom_hz", "damp_hz", "gain"}),
        ("Erosion2", "erosion", {"frequency_hz"}),
        ("Tube", "dynamic_tube", {"attack_ms", "release_ms"}),
        ("Operator", "operator_fm", {"opCutoff"}),
        ("FilterDelay", "filter_delay", {"level", "dry", "hz"}),
    )
    for name in (tag, kind)
}


def logarithmic(kind, key):
    if kind in ("FilterDelay", "filter_delay"):
        key = key.partition("_")[0]
    return key in LOG_CONTROLS.get(kind, ())


def in_range(value, bounds):
    """Reversed macro thresholds select the outside of the inclusive range."""
    low, high = sorted(bounds)
    return ((value >= low) & (value <= high)) ^ (bounds[0] > bounds[1])


def _inverse(function, target, high=1., iterations=36):
    low = 0.
    for _ in range(iterations):
        mid = (low + high)/2
        if function(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high)/2


def bezier_fraction(x, handles):
    x1, y1, x2, y2 = handles

    def cubic(t, a, b):
        return 3*(1-t)*t*((1-t)*a + t*b) + t**3

    t = _inverse(lambda t: cubic(t, x1, x2), x)
    return cubic(t, y1, y2)


def mixer_db(travel):
    return 34*(travel-1) - 144*max(0, .477-travel)**2 - 3.2*max(0, 1-travel/.045)**2


def mixer_travel(gain):
    if gain <= .000316228:
        return 0.
    return _inverse(mixer_db, 20*math.log10(gain), high=2., iterations=32)


# Utility is linear in dB above -17.5 dB. The power curve below the knee
# reaches silence with a continuous slope at the join.
UTILITY_KNEE = 10**(-17.5/20)
UTILITY_POWER = 35*math.log(10)/40


def utility_travel(gain):
    if gain < 0:
        raise ValueError("negative Utility gain")
    if gain < UTILITY_KNEE:
        return .5*(gain/UTILITY_KNEE)**(1/UTILITY_POWER)
    return 1 + 20*math.log10(gain)/35


def utility_gain(x):
    return UTILITY_KNEE*(2*x)**UTILITY_POWER if x < .5 else 10**(35*(x-1)/20)
