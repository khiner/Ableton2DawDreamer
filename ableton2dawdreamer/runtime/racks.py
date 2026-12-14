"""Walk rack mixers and route notes to instrument chains."""
from bisect import bisect_right
import math

from .midi import apply_midi


def strips(*tracks, audio_only=False):
    """Walk mixers in signal order. Parallel audio chains share the parent input."""
    for track in tracks:
        yield track
        if not audio_only and (rack := track.get("instrument")) and "chains" in rack:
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


def post_fx(track, notes, tempo, end_beat, echo_end=None):
    """Keep scale and release metadata until the final chain's MIDI effects."""
    patch = track.get("instrument") or {}
    return apply_midi(notes, track["midi"], tempo, end_beat=end_beat, echo_end_beat=echo_end,
                      include_release_velocity=patch.get("kind") == "sfizz", keep_context="chains" in patch)


def zone_gain(zone, position):
    lo, left, right, hi = zone
    if not lo <= position <= hi:
        return 0
    # Live includes the edge note in the fade, even at the quiet end.
    return min(1, (position-lo+1)/(left-lo+1), (hi-position+1)/(hi-right+1))


def selector_gain(rack, chain):
    if "selector" not in chain:
        return 1
    return math.sin(math.pi/2 * zone_gain(chain["selector"], rack["selector"]))


def route(chain, notes):
    if "receive" in chain:
        key = chain["receive"]
        if key is None:  # All Notes passes through the original pitch.
            return notes
        return [(chain["play"], *note[1:]) for note in notes if note[0] == key]
    result = []
    for pitch, velocity, *rest in notes:
        gain = zone_gain(chain["keys"], pitch) * zone_gain(chain["velocities"], velocity)
        if gain:
            result.append((pitch, max(1, gain * velocity), *rest))
    return result


def branches(rack, notes, tempo, end_beat, echo_end):
    """Yield each active chain's post-MIDI notes and pad choke boundaries."""
    groups = {}
    routed = []
    for chain in rack["chains"]:
        if not chain["instrument"]["enabled"] or not selector_gain(rack, chain):
            continue
        selected = route(chain, notes)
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
        active = post_fx(chain, selected, tempo, end_beat, echo_end)
        if active:
            yield chain, active, cuts


def choked_note(note, cuts):
    pitch, velocity, start, duration, *rest = note
    next_cut = bisect_right(cuts, start)
    if next_cut < len(cuts):
        duration = min(duration, cuts[next_cut] - start)
    return pitch, velocity, start, duration, *rest
