"""Walk rack mixers and route notes to instrument chains."""
from bisect import bisect_right

from .midi import format_notes, post_fx
from .zones import route, selector_gain


def strips(*tracks, audio_only=False):
    """Walk mixers in signal order. Parallel audio chains share the parent input."""
    for track in tracks:
        yield track
        if not audio_only:
            for rack in [*track.get("midi", ()), track.get("instrument", {})]:
                if "chains" in rack:
                    yield from strips(*rack["chains"], *rack.get("returns", ()))
        for effect in track.get("effects", ()):
            if effect.get("enabled", True) and "chains" in effect:
                yield from strips(*effect["chains"], audio_only=True)


def instruments(mixers):
    """Yield the playable patches, excluding rack containers and returns."""
    for mixer in mixers:
        patch = mixer.get("instrument")
        if patch and "chains" not in patch:
            yield patch


def instrument_notes(patch, notes):
    if "chains" in patch:
        return notes
    kind = patch["kind"]
    if kind == "sfizz":
        # Live truncates fractional velocities at the plug-in's MIDI 1 boundary.
        return [(p, int(v), t, length, int(release)) for p, v, t, length, release, *_ in notes]
    return format_notes(notes, include_expression=kind == "sampler",
                        quantize_velocity=kind not in ("sampler", "tension"))


def branches(rack, notes, tempo, end_beat, echo_end, *, rate=48000):
    """Yield each active chain's post-MIDI notes and pad choke boundaries."""
    groups = {}
    routed = []
    for chain in rack["chains"]:
        if not chain["instrument"]["enabled"] or not selector_gain(rack, chain):
            continue
        selected = route(rack, chain, notes)
        if not selected:
            continue
        if group := chain.get("choke"):
            groups.setdefault(group, set()).update(n[2] for n in selected)
        routed.append((chain, selected))
    for chain, selected in routed:
        cuts = []
        if group := chain.get("choke"):
            starts = {n[2] for n in selected}
            cuts = sorted(groups[group] - starts)
            if cuts:
                selected = [choked_note(note, cuts) for note in selected]
        active = post_fx(chain, selected, tempo, end_beat, echo_end, rate=rate)
        if active:
            yield chain, instrument_notes(chain["instrument"], active), cuts


def choked_note(note, cuts):
    pitch, velocity, start, duration, *rest = note
    next_cut = bisect_right(cuts, start)
    if next_cut < len(cuts):
        duration = min(duration, cuts[next_cut] - start)
    return pitch, velocity, start, duration, *rest
