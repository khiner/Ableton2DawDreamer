"""Resolve held notes and schedule recycled synth voices."""
import math
from operator import itemgetter
from typing import NamedTuple

from .parameters import envelope_value
from .physical import STRIKE_SYNTHS, SYNTHS

ALLOCATED = {"operator", "operator_fm", *STRIKE_SYNTHS}
FIXED_VOICES = SYNTHS | {"operator_fm"}
RETRIGGER_IN_PLACE = {"drift", "analog", "electric", "tension"}


def attack_order(notes):
    return sorted(notes, key=itemgetter(2))


def timed_notes(notes, frame):
    """Convert beat spans to nonempty, half-open frame intervals."""
    for key, velocity, start, duration in notes:
        begin = frame(start)
        yield key, velocity, begin, max(begin + 1, frame(start + duration))


def mono_events(notes, frame, priority):
    """Resolve each frame as a unit so simultaneous releases never retune a note."""
    changes = {}
    for i, (key, velocity, begin, end) in enumerate(timed_notes(notes, frame)):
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
    keep_phase: bool
    initial_phase: float = -1


def active_carriers(controls):
    return tuple(i for i in range(4) if controls.get(f"opOn{i}") and controls.get(f"opCarrier{i}"))


def moving_release(lane, off, tempo, scale, cutoff, bound):
    """A changing release ends when elapsed time catches its moving deadline."""
    def deadline(age):
        return scale * envelope_value(lane, off + age * tempo/60, log=True)

    initial = deadline(0)
    if off >= lane[-1][0]:
        return initial*cutoff
    # A static exponential release can retire early at the silence threshold.
    # Once its duration moves, keep the voice through the final envelope stage.
    moving = False
    for ms in range(1, math.ceil(bound * 1000)):
        age = ms / 1000
        length = deadline(age)
        moving = moving or length != initial
        if age >= length or (not moving and age >= initial*cutoff):
            return age
    return bound


def release_occupancy(device, key, velocity, duration, bound, off, tempo):
    """Calculate when a flat carrier becomes available for another attack."""
    c = device["controls"]
    if device["kind"] == "drift":
        if device.get("automation") or c.get("polyPhaseReset"):
            return bound / 2
        # Release starts at the current ADS level and ends at -60 dB.
        if duration < c["attack"]:
            level = duration / c["attack"]
        else:
            decay = (duration - c["attack"]) / max(1e-9, c["decay"])
            level = c["sustain"] + (1-c["sustain"])*.001**decay
        return min(bound / 2, c["release"] * (1 + math.log10(max(.001, level))/3))
    if device["kind"] == "operator":
        return min(bound, c["release"])
    if device["kind"] != "operator_fm":
        return bound
    lanes = device.get("automation", {})
    if (any(not name.startswith("opRelease") for name in lanes) or device.get("filter_tail_seconds")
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
        lane = lanes.get(f"opRelease{i}")
        length = (moving_release(lane, off, tempo, scale, cutoff, bound) if lane
                  else scale*c[f"opRelease{i}"]*cutoff)
        longest = max(longest, length + .001)
    return min(bound, longest)


class DriftBanks:
    """Four oscillators share a clock that sleeps when the bank is quiet."""

    def __init__(self, device, rate):
        self.rate = rate
        self.count = device["voices"]
        controls = device["controls"]
        self.tune = controls.get("transpose", 0) + controls.get("tune", 0)
        self.index = 0
        self.clocks = {}
        self.oscillators = {}
        self.keys = {}

    def strike(self, key, begin, free, overlapping, repeat):
        if repeat:
            self.index = self.keys[key]
        elif overlapping:
            self.index = (self.index + 1) % self.count
        self.keys[key] = self.index
        bank = self.index // 4
        origin, stop = self.clocks.get(bank, (begin, begin))
        origin += max(0, begin-stop)
        self.clocks[bank] = origin, max(stop, free)
        # Unused voices run at A4. Recycled voices retain their last pitch
        # until the next strike, including the releases of their neighbours.
        time = (begin-origin) / self.rate
        last, phase, hz = self.oscillators.get(self.index, (0, 0, 440))
        phase = (phase + (time-last)*hz) % 1
        self.oscillators[self.index] = time, phase, 440*2**((key+self.tune-69)/12)
        return phase


def allocate(device, notes, tempo, rate, release):
    kind = device["kind"]
    if device.get("mono_schedule") or device.get("drift_voice_mode"):
        return []
    reuse = kind in RETRIGGER_IN_PLACE
    if not reuse and kind not in ALLOCATED:
        return []
    scale = 60 * rate / tempo
    slots = []
    # Native fixed voices can lose attacks once every slot has been used.
    explicit = kind in FIXED_VOICES and len(notes) > device["voices"]
    analog = kind == "analog"
    banks = DriftBanks(device, rate) if kind == "drift" and not device["controls"].get("polyPhaseReset") else None
    retrigger = device.get("retrigger", True)
    for key, velocity, begin, end in timed_notes(attack_order(notes), lambda beat: round(beat * scale)):
        # Analog retains each key's oscillator phase even after it falls silent.
        same = next((s for s in reversed(slots)
                     if s[-1].pitch == key and (analog or s[-1].free > begin)), None)
        if same and (retrigger or same[-1].end > begin):
            explicit = True
        slot = same if retrigger else None
        if not slot and not analog:
            slot = next((s for s in slots if s[-1].free <= begin), None)
        if slot is None:
            if len(slots) < device["voices"]:
                slot = []
                slots.append(slot)
            else:
                slot = min(slots, key=lambda s: (s[-1].free > begin, s[-1].end > begin, s[-1].start))
        # A new strike on a releasing key reuses the voice without a steal fade.
        repeat_key = reuse and slot is same
        delayed = bool(slot and slot[-1].free > begin and not repeat_key)
        if repeat_key and slot[-1].start + 1 < begin <= slot[-1].end:
            # Leave a low gate before a repeated attack, even if notes overlap.
            slot[-1] = slot[-1]._replace(end=begin-1)
        tail = release_occupancy(device, key, velocity, (end - begin) / rate, release, end / scale, tempo)
        free = end + round(rate*tail)
        phase = -1
        if banks:
            overlapping = any(s and s[-1].free > begin for s in slots)
            initial = banks.strike(key, begin, free, overlapping, repeat_key)
            if not repeat_key and (overlapping or len(slots) > 1):
                explicit = True
                phase = initial
        slot.append(Trigger(key, velocity, begin, end, delayed, free,
                            keep_phase=analog and bool(slot) and not delayed, initial_phase=phase))
    return slots if explicit else []


def control_buffer(slot, rate, release, limit_frames=None, *, drift=False, glide=None):
    import numpy as np

    final = max(note.end for note in slot) + round(rate * release) + 2
    if limit_frames is not None:
        final = min(final, limit_frames)
    fade = round(.001 * rate)
    lanes = np.zeros((5 if drift or glide is not None else 4, final), dtype=np.float32)
    lanes[3] = 1
    if drift:
        lanes[4] = -1
    elif glide is not None:
        prior = glide[0, :final]
        lanes[4, :len(prior)] = prior
    for i, note in enumerate(slot):
        if note.start >= final:
            break
        onset = note.start + (fade if note.stolen else 0)
        following = slot[i+1] if i+1 < len(slot) else None
        stop = min(final, following.start) if following else final
        if stop <= onset:
            continue
        lanes[0, onset:stop] = 440 * 2**((note.pitch-69)/12)
        lanes[1, onset:stop] = note.velocity / 127
        lanes[2, onset:min(note.end, stop)] = 1
        if drift:
            lanes[4, onset] = note.initial_phase
        if note.keep_phase:
            lanes[2, onset] = 2  # Retrigger the envelopes only.
        if stop < final and following.stolen:
            stop_fade = min(final, stop+fade, slot[i+2].start if i+2 < len(slot) else final)
            lanes[:2, stop:stop_fade] = lanes[:2, stop-1:stop]
            lanes[3, stop:stop_fade] = 1 - np.arange(stop_fade-stop)/max(1, fade)
    return lanes
