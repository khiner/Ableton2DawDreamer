"""Resolve signal paths in processing order, keeping sums in Arrangement order."""
from graphlib import CycleError, TopologicalSorter
from typing import NamedTuple

from .racks import strips


def enabled_inserts(strip):
    return ((index, effect) for index, effect in enumerate(strip["effects"]) if effect.get("enabled", True))


class Route(NamedTuple):
    track: dict
    tap: str = "PostMixerOut"
    gain: float = 1
    lane: list | None = None


def send(track, destination):
    tap = "PreFader" if destination in track.get("pre_sends", ()) else "PostFader"
    lane = track.get("send_automation", {}).get(destination)
    return Route(track, tap, track["sends"].get(destination, 0), lane)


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

    dependencies = {key: {route.track["id"] for route in buses.get(key, ())} for key in by_id}
    for track in (*tracks, *returns, main):
        effects = (fx for strip in strips(track) for _, fx in enabled_inserts(strip))
        for effect in effects:
            for field, label in (("midi_source", "MIDI"), ("sidechain", "sidechain")):
                if field not in effect:
                    continue
                source = effect[field]["track"]
                if source not in by_id:
                    raise ValueError(f'{track["name"]}: missing {label} source {source}')
                if field == "sidechain" and track["id"] in dependencies:
                    dependencies[track["id"]].add(source)
    try:
        order = TopologicalSorter(dependencies).static_order()
        plan = [(by_id[key], buses.get(key)) for key in order]
    except CycleError as exc:
        kind = "audio" if any(key in buses for key in exc.args[1]) else "sidechain"
        raise ValueError(f"{kind} routing cycle: " + " -> ".join(exc.args[1])) from exc

    plan.extend((bus, [send(track, bus["id"]) for track in tracks]) for bus in returns if bus["direct"])
    direct = [Route(t) for t in (*tracks, *returns) if t["direct"]]
    # A fully silent Main still needs its upstream graph for diagnostic taps.
    plan.append((main, direct or [Route(t, gain=0) for t in tracks]))
    return plan
