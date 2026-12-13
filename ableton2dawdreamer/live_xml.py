"""Read static scalar parameters from a saved Live device."""

import math

SYNC_BEATS = (32, 24, 16, 12, 8, 6, 4, 3, 2, 1.5, 4/3, 1.25, 1,
              .75, 2/3, .5, 1/3, .25, 1/6, .125, 1/12, .0625)
DELAY_SIXTEENTHS = (1, 2, 3, 4, 5, 6, 8, 16)


def value(node, path, default=None):
    item = node.find(path)
    if item is None:
        if default is not None:
            return default
        raise ValueError(f"missing {node.tag}/{path}")
    manual = item.find("Manual")
    try:
        return (manual if manual is not None else item).attrib["Value"]
    except KeyError as error:
        raise ValueError(f"missing {node.tag}/{path}/Value") from error


def require(node, settings):
    for key, expected in settings.items():
        actual = value(node, key)
        if actual != str(expected):
            try:
                if math.isclose(float(actual), float(expected)):
                    continue
            except ValueError:
                pass
            raise ValueError(f"{node.tag}/{key} = {actual} (requires {expected})")


def fixed_tempo(main, *, reject_changes=False):
    """Read the initial Arrangement tempo, including Live's negative-time envelope event."""
    tempo = float(value(main, "DeviceChain/Mixer/Tempo"))
    target = main.find("DeviceChain/Mixer/Tempo/AutomationTarget")
    if target is not None:
        for envelope in main.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope"):
            if value(envelope, "EnvelopeTarget/PointeeId") != target.get("Id"):
                continue
            events = [(float(event.attrib["Time"]), event) for event in envelope.findall("Automation/Events/*")]
            if reject_changes and any(not math.isfinite(time) or time >= 0 for time, _ in events):
                raise ValueError("DeviceChain/Mixer/Tempo automation requires a fixed tempo")
            initial = [event for time, event in events if time < 0]
            if initial:
                if len(initial) != 1 or initial[0].tag != "FloatEvent":
                    raise ValueError("unsupported initial tempo envelope")
                tempo = float(initial[0].attrib["Value"])
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError("invalid project tempo")
    return tempo


def number(node, path, low=-math.inf, high=math.inf):
    """Read a finite numeric control within its saved range."""
    raw = value(node, path)
    try:
        result = float(raw)
    except ValueError:
        result = math.nan
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{node.tag}/{path} = {raw} (requires {low} through {high})")
    return result


def integer(node, path, high, *, low=0):
    result = number(node, path, low, high)
    if not result.is_integer():
        raise ValueError(f"{node.tag}/{path} = {result} (requires an integer)")
    return int(result)


def exact_choice(node, path, *allowed):
    raw = value(node, path)
    if raw not in allowed:
        raise ValueError(f"{node.tag}/{path} = {raw} (requires {' or '.join(allowed)})")
    return raw


def flag(node, path):
    return int(exact_choice(node, path, "true", "false") == "true")


def sidechain_track(route, protocol, *taps):
    prefix = f"{protocol}/Track."
    track, _, tap = route.removeprefix(prefix).partition("/")
    if route.startswith(prefix) and track.isdigit() and tap in taps:
        return {"track": "MidiTrack" + track, "tap": "PostMixerOut" if tap == "TrackOut" else tap}


def midi_sidechain(dev):
    """Read the MIDI tap used for pitch or gate, if enabled."""
    if dev.tag == "Corpus":
        if not (flag(dev, "MidiPitch") or flag(dev, "MidiGate")):
            return None
        path = "SideChain/RoutedInput/Routable/Target"
    elif dev.tag == "Shifter" and value(dev, "Global_PitchMode") == "1":
        path = "MidiSideChain/RoutedInput/Routable/Target"
    else:
        return None
    target = value(dev, path)
    if dev.tag == "Corpus" and target == "MidiIn/None":
        return None
    source = sidechain_track(target, "MidiIn", "PreFxOut", "PostFxOut")
    if source is None:
        raise ValueError(f"{dev.tag}/{path} = {target} (requires a MIDI track source)")
    return source


def sidechain_source(device):
    route = value(device, "SideChain/RoutedInput/Routable/Target")
    source = sidechain_track(route, "AudioIn", "PostFxOut", "PostMixerOut", "TrackOut")
    if source is None:
        raise ValueError(f"{device.tag}: unsupported sidechain input {route}")
    return source


def detector_input(dev):
    return dict(detector_gain=number(dev, "SideChain/RoutedInput/Volume", 0, 16),
                detector_mix=number(dev, "SideChain/DryWet", 0, 1))


def detector_eq(dev, prefix, mode):
    return dict(detector_eq=1, detector_mode=mode,
                detector_hz=number(dev, prefix + "Freq", 20, 20000),
                detector_q=number(dev, prefix + "Q", .1, 18),
                detector_db=number(dev, prefix + "Gain", -24, 24))


def checked_tempo(tempo):
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError(f"invalid project tempo {tempo}")
    return tempo


class Parameter:
    """A saved knob or switch and its matching Arrangement event type."""

    def __init__(self, path, reader, *bounds):
        self.path = path
        self.reader = reader
        self.bounds = bounds

    def read(self, device):
        return self.reader(device, self.path, *self.bounds)


def automation_targets(parameters):
    events = {flag: "BoolEvent", integer: "EnumEvent"}
    return {p.path: (label, events[p.reader]) if p.reader in events else label
            for label, p in parameters.items()}


def read_controls(device, parameters):
    return {name: p.read(device) for name, p in parameters.items()}
