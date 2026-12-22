"""Resolve signal paths in processing order, keeping sums in Arrangement order."""
from bisect import bisect_right
from graphlib import CycleError, TopologicalSorter
from typing import NamedTuple

from . import racks
from .midi import UnboundedNoteEcho, attack_order, post_fx, retrigger
from .parameters import envelope_value
from .performance import controller_points


def enabled_inserts(strip):
    return ((index, effect) for index, effect in enumerate(strip["effects"]) if effect.get("enabled", True))


def processing_order(dependencies, buses=None):
    try:
        yield from TopologicalSorter(dependencies).static_order()
    except CycleError as error:
        cycle = error.args[1]
        kind = "MIDI"
        if buses is not None:
            kind = "audio" if any(key in buses for key in cycle) else "sidechain"
        raise ValueError(f"{kind} routing cycle: " + " -> ".join(cycle)) from error


class MidiRouting:
    """Resolve monitor inputs before synthesis. Fan-out shares each track's MIDI effects."""

    def __init__(self, tracks, tempo, end, rate, limit=None, *, solo=()):
        self.tempo, self.end, self.rate, self.limit = tempo, end, rate, limit
        self.tracks = {t["id"]: t for t in tracks if "notes" in t}
        self.inputs, self.outputs = {}, {}
        self.bounded = set()
        self.solo = set(solo)
        dependencies = {key: [s["track"] for s in t.get("midi_inputs", ())]
                        for key, t in self.tracks.items()}
        for key in processing_order(dependencies):
            if key not in self.tracks:
                raise ValueError(f"missing MIDI source {key}")
            track = self.tracks[key]
            # Live plays a zero-length note for one sample. Resolve it at the replay
            # rate before MIDI effects and routed taps, not when exporting beats.
            notes = [(*n[:3], tempo / (60 * rate), *n[4:]) if n[3] == 0 else n for n in track["notes"]]
            lanes = track.get("midi_controllers", {})
            if sources := track.get("midi_inputs"):
                # Solo follows MIDI To, but a separate MIDI From listener stays silent.
                if self.solo and key not in self.solo:
                    selected = [s for s in sources if s["tap"] == "TrackOut" and s["track"] in self.solo]
                    if selected:
                        self.solo.add(key)
                        sources = selected
                parts, controls = zip((notes, lanes), *(self.tap(s) for s in sources))
                notes = attack_order(n for part in parts for n in part)
                if sum(bool(part) for part in parts) > 1:
                    notes = retrigger(notes)
                lanes = merge_controllers(controls, rate, tempo)
                if self.bounded.intersection(dependencies[key]):
                    self.bounded.add(key)
            self.inputs[key] = notes, lanes

    def with_echo_limit(self, track, process, *args, **kwargs):
        """Only truncate infinite echoes, including those inside rack chains."""
        try:
            return process(track, *args, **kwargs)
        except UnboundedNoteEcho as error:
            if self.limit is None:
                raise UnboundedNoteEcho(f"{track['name']}: {error}") from None
            self.bounded.add(track["id"])
            return process(track, *args, echo_end=self.limit, **kwargs)

    def post_fx(self, key):
        if key not in self.outputs:
            notes, lanes = self.inputs[key]
            events = self.with_echo_limit(self.tracks[key], post_fx, notes, self.tempo, self.end, rate=self.rate)
            self.outputs[key] = events, lanes
        return self.outputs[key]

    def performance(self, track):
        patch = track["instrument"]
        if not patch.get("enabled", True):
            return [], {}
        notes, lanes = self.post_fx(track["id"])
        return racks.instrument_notes(patch, notes), lanes

    def tap(self, source):
        key, tap = source["track"], source["tap"]
        if key not in self.inputs:
            raise ValueError(f"missing MIDI source {key}")
        if tap == "PreFxOut":
            return self.inputs[key]
        if tap == "PostFxOut":
            return self.post_fx(key)
        if tap != "TrackOut":
            raise ValueError(f"unsupported MIDI tap {tap}")
        # Only MIDI To follows the track activator.
        track = self.tracks[key]
        if track.get("midi_muted"):
            return [], {}
        if not (switches := track.get("speaker")):
            return self.post_fx(key)
        # Muting releases held keys. Controllers hold the last transmitted value.
        notes, lanes = self.post_fx(key)
        off = [t for t, enabled in switches if not enabled] + [float("inf")]
        notes = [(p, v, t, min(d, off[bisect_right(off, t)] - t), *rest)
                 for p, v, t, d, *rest in notes if envelope_value(switches, t, stepped=True)]
        return notes, merge_controllers([lanes], self.rate, self.tempo, switches)


def merge_controllers(streams, rate, tempo, switches=None):
    """Interleave simultaneous channel messages in stable source order."""
    by_name = {}
    for lanes in streams:
        for name, points in lanes.items():
            by_name.setdefault(name, []).append(points)
    result = {}
    for name, parts in by_name.items():
        if len(parts) == 1 and not switches:
            result[name] = parts[0]
            continue
        # Resolve competing ramps on their MIDI clocks. Hold between messages.
        events = {}
        for points in parts:
            events.update(controller_points(points, rate, tempo, pitch_bend=name == "pitch_bend"))
        lane = []
        for frame, v in sorted(events.items()):
            beat = frame * tempo / (60 * rate)
            if switches and not envelope_value(switches, beat, stepped=True):
                continue
            if lane:
                lane.append([beat, lane[-1][1]])
            lane.append([beat, v])
        if lane:
            result[name] = lane
    return result


class Route(NamedTuple):
    track: dict
    tap: str = "PostMixerOut"
    gain: float = 1
    lane: list | None = None


def routing_plan(song):
    """Pair each strip with its inputs. Only instrument and clip tracks have no bus."""
    tracks, returns, main = song["tracks"], song["returns"], song["main"]
    by_id = {t["id"]: t for t in tracks}
    buses = {t["id"]: [] for t in tracks if t.get("bus")}
    for key, track in by_id.items():
        # Audio To and monitored Audio From can both feed the same bus.
        if target := track.get("output"):
            if target not in buses:
                raise ValueError(f'{track["name"]}: missing or unmonitored destination {target}')
            buses[target].append(Route(track))
        if source := track.get("audio_input"):
            tap = source["tap"]
            if key not in buses or tap not in ("PreFxOut", "PostFxOut", "PostMixerOut"):
                raise ValueError(f'{track["name"]}: invalid monitored input')
            if source["track"] not in by_id:
                raise ValueError(f'{key}: missing audio source {source["track"]}')
            buses[key].append(Route(by_id[source["track"]], tap))

    # A return can feed another return without sending its own output to Main.
    channels = [*tracks, *returns]
    sends = {t["id"]: [] for t in returns}
    by_id.update((t["id"], t) for t in returns)
    for track in channels:
        gains, lanes = track.get("sends", {}), track.get("send_automation", {})
        for key in gains.keys() | lanes.keys():
            if key in sends and (gains.get(key) or key in lanes):
                tap = "PreFader" if key in track.get("pre_sends", ()) else "PostFader"
                sends[key].append(Route(track, tap, gains.get(key, 0), lanes.get(key)))
    buses.update(sends)

    dependencies = {key: {route.track["id"] for route in buses.get(key, ())} for key in by_id}
    for track in (*channels, main):
        effects = (fx for strip in racks.strips(track) for _, fx in enabled_inserts(strip))
        for effect in effects:
            for field, label in (("midi_source", "MIDI"), ("sidechain", "sidechain")):
                if field not in effect:
                    continue
                source = effect[field]["track"]
                if source not in by_id:
                    raise ValueError(f'{track["name"]}: missing {label} source {source}')
                if field == "sidechain" and track["id"] in dependencies:
                    if source == track["id"] and effect[field]["tap"] == "PreFxOut":
                        continue  # The strip input already exists before the first insert.
                    dependencies[track["id"]].add(source)
    plan = [(by_id[key], buses.get(key)) for key in processing_order(dependencies, buses)]

    direct = [Route(t) for t in channels if t["direct"]]
    # A fully silent Main still needs its upstream graph for diagnostic taps.
    plan.append((main, direct or [Route(t, gain=0) for t in tracks]))
    return plan


def solo_mix(song, plan, solos):
    """Separate bus inputs needed for processing from strips heard in the mix."""
    if not solos:
        return set()
    returns = {t["id"] for t in song["returns"]}
    channels = plan[:-1]
    required, audible = set(solos), set(solos)
    # A soloed return or Audio From listener needs its inputs without their dry mix.
    for track, routes in reversed(channels):
        key = track["id"]
        if key in required:
            required.update(r.track["id"] for r in routes or ())
        if key in audible:
            audible.update(r.track["id"] for r in routes or () if r.track.get("output") == key)
    # Follow Audio To and sends downstream. Independent monitoring taps stay isolated.
    for track, routes in channels:
        key = track["id"]
        if key in returns:
            if song.get("solo_in_place", True) and any(r.track["id"] in audible for r in routes):
                audible.add(key)
        elif key in audible and track.get("output"):
            audible.add(track["output"])
    # Keep detector taps available, including the inputs of an inaudible group.
    for track, routes in plan:
        key = track["id"]
        if track is not song["main"] and key not in required and key not in audible:
            continue
        allowed = required if key in required else audible
        for i, route in enumerate(routes or ()):
            if route.track["id"] not in allowed:
                routes[i] = Route(route.track, route.tap, 0)
    return {t["id"] for t, _ in channels} - audible
