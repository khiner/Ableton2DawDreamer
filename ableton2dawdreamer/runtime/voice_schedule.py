"""Resolve held notes and schedule recycled synth voices."""
import math
from operator import itemgetter
from typing import NamedTuple

from .physical import STRIKE_CONTROLLERS

ALLOCATED = {"operator", "operator_fm", *STRIKE_CONTROLLERS}
FIXED_VOICES = {"analog", "operator_fm", *STRIKE_CONTROLLERS}


def mono_events(notes, frame, priority):
    """Resolve each frame as a unit so simultaneous releases never retune a note."""
    changes = {}
    for i, (key, velocity, start, duration) in enumerate(notes):
        begin = frame(start)
        end = max(begin + 1, frame(start + duration))
        changes.setdefault(begin, ([], []))[1].append((i, key, velocity))
        changes.setdefault(end, ([], []))[0].append(i)
    held = {}
    events = {0: (None, False)}
    for time, (offs, ons) in sorted(changes.items()):
        for i in offs:
            del held[i]
        overlap = bool(held)
        for note in ons:
            held[note[0]] = note
        if priority == 2:  # last note
            target = next(reversed(held.values()), None)
        else:
            choose = max if priority == 0 else min
            target = choose(held.values(), key=itemgetter(1), default=None)
        events[time] = target, overlap
    return events


class Trigger(NamedTuple):
    pitch: int
    velocity: int
    start: int
    end: int
    stolen: bool
    free: int


def active_carriers(controls):
    return tuple(i for i in range(4) if controls.get(f"opOn{i}") and controls.get(f"opCarrier{i}"))


def release_occupancy(device, key, velocity, duration, bound):
    """Calculate the exponential cutoff for constant, flat carrier envelopes."""
    c = device["controls"]
    if device["kind"] == "operator":
        return min(bound, c["release"])
    if device["kind"] != "operator_fm":
        return bound
    if (device.get("automation") or device.get("filter_tail_seconds")
            or any(c.get(f"opMatrix{source}Time") for source in ("Pressure", "Key", "Velocity"))
            or c.get("opPitchBTarget") == 23 or c.get("opLfoSecondaryTarget") == 23):
        return bound
    longest = 0
    gain = velocity / 127
    for i in active_carriers(c):
        scale = 2 ** (3*(c["opEnvTime"] + c["opEnvKeyTime"]*(70-key)/64)
                      + 8*(.55-gain)*c[f"opVelocityTime{i}"])
        peak, sustain = c[f"opPeak{i}"], c[f"opSustain{i}"]
        if (peak != sustain or c.get(f"opEnd{i}", 0) or c[f"opLoopMode{i}"]
                or duration < c[f"opAttack{i}"]*max(1, scale)
                or c[f"opReleaseCurve{i}"] != 1):
            return bound
        level = c[f"opLevel{i}"] * (1+c[f"opVelocity{i}"]*(2*gain-1))**2
        speed = max(1, math.log(max(1, 16000*peak*level)))
        cutoff = min(1, math.log(max(1, peak/.001))/speed)
        longest = max(longest, scale*c[f"opRelease{i}"]*cutoff + .001)
    return min(bound, longest)


def allocate(device, notes, tempo, rate, release):
    if device["kind"] not in ALLOCATED or device.get("mono_schedule"):
        return []
    scale = 60 * rate / tempo
    slots = []
    # A native FM voice kept alive across quiet envelope stages can lose the
    # next attack after the allocator reuses it. Drive recycled voices directly.
    explicit = device["kind"] != "operator" and len(notes) > device["voices"]
    retrigger = device.get("retrigger", True)
    for key, velocity, start, duration in sorted(notes, key=lambda n: n[2]):
        begin = round(start * scale)
        end = max(begin + 1, round((start + duration) * scale))
        same = next((s for s in reversed(slots) if s[-1].pitch == key and s[-1].free > begin), None)
        if same is not None and (retrigger or same[-1].end > begin):
            explicit = True
        slot = same if same and retrigger else next((s for s in slots if s[-1].free <= begin), None)
        if slot is None:
            if len(slots) < device["voices"]:
                slot = []
                slots.append(slot)
            else:
                slot = min(slots, key=lambda s: (s[-1].end > begin, s[-1].start))
        delayed = bool(slot and slot[-1].free > begin)
        tail = release_occupancy(device, key, velocity, (end - begin) / rate, release)
        slot.append(Trigger(key, velocity, begin, end, delayed, end + round(rate*tail)))
    return slots if explicit else []


def control_buffer(slot, rate, release, limit_frames=None):
    import numpy as np

    final = max(note.end for note in slot) + round(rate * release) + 2
    if limit_frames is not None:
        final = min(final, limit_frames)
    fade = round(.001 * rate)
    lanes = np.zeros((4, final), dtype=np.float32)
    lanes[3] = 1
    for i, (key, velocity, begin, end, stolen, _) in enumerate(slot):
        onset = begin + (fade if stolen else 0)
        following = slot[i+1] if i+1 < len(slot) else None
        stop = following.start if following else final
        if stop <= onset:
            continue
        lanes[0, onset:stop] = 440 * 2**((key-69)/12)
        lanes[1, onset:stop] = velocity / 127
        lanes[2, onset:min(end, stop)] = 1
        if following and following.stolen:
            stop_fade = min(final, stop+fade, slot[i+2].start if i+2 < len(slot) else final)
            lanes[:2, stop:stop_fade] = lanes[:2, stop-1:stop]
            lanes[3, stop:stop_fade] = 1 - np.arange(stop_fade-stop)/max(1, fade)
    return lanes
