"""Resolve track detector inputs before constructing the audio graph."""
from graphlib import CycleError, TopologicalSorter
from itertools import chain

from .racks import strips


def enabled_inserts(strip):
    return ((index, effect) for index, effect in enumerate(strip["effects"]) if effect.get("enabled", True))


def track_order(song):
    dependencies = {track["id"]: set() for track in song["tracks"]}
    for strip in [*song["tracks"], *song["returns"], song["main"]]:
        for _, effect in chain.from_iterable(map(enabled_inserts, strips(strip))):
            if "midi_source" in effect and effect["midi_source"]["track"] not in dependencies:
                raise ValueError(f'{strip["name"]}: missing MIDI source {effect["midi_source"]["track"]}')
            if "sidechain" not in effect:
                continue
            source = effect["sidechain"]["track"]
            if source not in dependencies:
                raise ValueError(f'{strip["name"]}: missing sidechain source {source}')
            if strip["id"] in dependencies:
                dependencies[strip["id"]].add(source)
    try:
        return tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError("sidechain routing cycle: " + " -> ".join(exc.args[1])) from exc
