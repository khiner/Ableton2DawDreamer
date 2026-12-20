"""Read saved Live parameters, clip timing and envelopes."""

from functools import cached_property
import math

from .runtime.parameters import DELAY_SIXTEENTHS, DIVISORS, envelope_segments, envelope_value

SYNC_BEATS = (32, 24, 16, 12, 8, 6, 4, 3, 2, 1.5, 4/3, 1.25, 1,
              .75, 2/3, .5, 1/3, .25, 1/6, .125, 1/12, .0625)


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


def automation_point(event, label, expected="FloatEvent"):
    if event.tag != expected:
        raise ValueError(f"unsupported event {event.tag} for {label}")
    time = float(event.get("Time", "nan"))
    raw = event.get("Value", "nan")
    if expected == "BoolEvent" and raw not in ("true", "false"):
        raise ValueError(f"invalid switch value {raw} for {label}")
    setting = float(raw == "true") if expected == "BoolEvent" else float(raw)
    if not math.isfinite(time) or not math.isfinite(setting):
        raise ValueError(f"nonfinite automation for {label}")
    if expected == "EnumEvent" and not setting.is_integer():
        raise ValueError(f"invalid enum value {raw} for {label}")
    point = [time, setting]
    if any(k.startswith("CurveControl") for k in event.attrib):
        if expected != "FloatEvent":
            raise ValueError(f"unsupported automation curve for {label}")
        # Live omits individual coordinates at the neutral midpoint.
        handles = [float(event.get("CurveControl" + k, ".5")) for k in ("1X", "1Y", "2X", "2Y")]
        if not all(0 <= x <= 1 for x in handles):
            raise ValueError(f"invalid curve control for {label}")
        point.append(handles)
    return point


class ArrangementClip:
    """A placed event. Notes, audio and linked envelopes share its local clock."""

    def __init__(self, node):
        self.node = node
        start = number(node, "CurrentStart", 0)
        self.bounds = start, number(node, "CurrentEnd", start)

    @cached_property
    def loop(self):
        return loop_settings(self.node)

    @cached_property
    def envelopes(self):
        lanes = {}
        for env in self.node.findall("Envelopes/Envelopes/*"):
            target = value(env, "EnvelopeTarget/PointeeId")
            if target in lanes:
                raise ValueError(f"duplicate clip envelope for {target}")
            points = [automation_point(e, target) for e in env.findall("Automation/Events/*")]
            if any(a[0] > b[0] for a, b in zip(points, points[1:])):
                raise ValueError(f"unordered clip envelope for {target}")
            if not points:
                continue
            lane = lanes[target] = {"points": points}
            slot = env.find("LoopSlot/Value")
            if slot is None or not len(slot):
                continue
            lane.update(loop_settings(slot))
            end = lane["loop_end"]
            if not lane["loop"] and points[-1][0] > end:
                # Hold a one-shot envelope at its end even as the notes loop.
                linear = list(envelope_segments(points))
                last = envelope_value(linear, end, left_limit=True)
                lane["points"] = [p for p in linear if p[0] < end] + [[end, last]]
        return lanes

    def sequencer_lanes(self, targets):
        try:
            return {targets[key]: lane for key, lane in self.envelopes.items()}
        except KeyError as error:
            raise ValueError(f"unsupported clip envelope target {error.args[0]}") from None


def loop_settings(owner):
    loop = owner.find("Loop")
    if loop is None:
        raise ValueError("missing clip loop")
    left, right = number(loop, "LoopStart"), number(loop, "LoopEnd")
    offset = left + number(loop, "StartRelative")
    repeat = bool(flag(loop, "LoopOn"))
    if not math.isfinite(offset) or (owner.tag != "MidiClip" and offset > right) or (repeat and max(left, offset) >= right):
        raise ValueError("invalid clip loop")
    return dict(offset=offset, loop_start=left, loop_end=right, loop=repeat)


def enabled_notes(clip):
    """Iterate active notes in their saved pitch lanes, including Groove Pool patterns."""
    for lane in clip.findall("Notes/KeyTracks/KeyTrack"):
        pitch = int(value(lane, "MidiKey"))
        for note in lane.findall("Notes/MidiNoteEvent"):
            if note.get("IsEnabled") != "false":
                yield pitch, note


def clip_targets(track, fields):
    """Resolve the sequencer's envelope IDs once for all clips on this track."""
    return {node.get("Id"): key for path, key in fields.items()
            if (node := track.find("DeviceChain/MainSequencer/" + path)) is not None}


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
    source = sidechain_track(route, "AudioIn", "PreFxOut", "PostFxOut", "PostMixerOut", "TrackOut")
    if source is None:
        raise ValueError(f"{device.tag}: unsupported sidechain input {route}")
    return source


def detector_source(dev, controls, automation):
    route = value(dev, "SideChain/RoutedInput/Routable/Target")
    switches = (automation or {}).get("detector_external", ())
    mapped = value(dev, "SideChain/OnOff/KeyMidi/Channel", "") == "16"
    may_use_key = mapped or controls["detector_external"] or any(point[1] for point in switches)
    return sidechain_source(dev) if may_use_key and route != "AudioIn/None" else None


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

    def __init__(self, path, reader, *bounds, **options):
        self.options = options
        self.path = path
        self.reader = reader
        self.bounds = bounds

    def read(self, device):
        return self.reader(device, self.path, *self.bounds, **self.options)


def automation_targets(parameters):
    events = {flag: "BoolEvent", integer: "EnumEvent"}
    return {p.path: (label, events[p.reader]) if p.reader in events else label
            for label, p in parameters.items()}


def read_controls(device, parameters):
    controls = {name: p.read(device) for name, p in parameters.items()}
    for key, divisor in DIVISORS.get(device.tag, {}).items():
        if key in controls:
            controls[key] /= divisor
    return controls
