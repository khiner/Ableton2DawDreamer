"""Resolve held notes and schedule recycled synth voices."""
import math
from operator import itemgetter
from typing import NamedTuple

from . import TIME_TICKS, timeline_frame
from .midi import attack_order, midi_hz
from .parameters import envelope_value
from .physical import STRIKE_SYNTHS, SYNTHS

ALLOCATED = {"operator", "operator_fm", *STRIKE_SYNTHS}
FIXED_VOICES = SYNTHS | {"operator_fm"}
SCHEDULED_SYNTHS = FIXED_VOICES | {"operator", "drift"}
RETRIGGER_IN_PLACE = {"drift", "analog", "electric", "tension"}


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
    velocity: float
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


def release_fraction(gain, sensitivity, peak=1, level=1):
    """Fraction of Operator's exponential release before the final 1 ms fade."""
    level *= (1 + sensitivity*(2*gain-1))**2
    speed = max(1, math.log(max(1, 16000*peak*level)))
    return min(1, math.log(max(1, peak/.001))/speed)


def release_occupancy(device, key, velocity, duration, bound, off, tempo):
    """Calculate when a flat carrier becomes available for another attack."""
    kind, c = device["kind"], device["controls"]
    lanes = device.get("automation", {})
    gain = velocity / 127
    if kind == "operator":
        length = c["release"]
        if not lanes and c.get("sustain") == 1 and duration >= c["attack"]:
            length = length * release_fraction(gain, c["sensitivity"]) + .001
        return min(bound, length)
    if kind != "operator_fm":
        return bound
    if (any(not name.startswith("opRelease") for name in lanes) or device.get("filter_tail_seconds")
            or any(c.get(f"opMatrix{source}Time") for source in ("Pressure", "Key", "Velocity"))
            or c.get("opPitchBTarget") == 23 or c.get("opLfoSecondaryTarget") == 23):
        return bound
    longest = 0
    for i in active_carriers(c):
        scale = 2 ** (3*(c["opEnvTime"] + c["opEnvKeyTime"]*(70-key)/64)
                      + 8*(.55-gain)*c[f"opVelocityTime{i}"])
        peak, sustain = c[f"opPeak{i}"], c[f"opSustain{i}"]
        if (peak != sustain or c.get(f"opEnd{i}", 0) or c[f"opLoopMode{i}"]
                or duration < c[f"opAttack{i}"]*max(1, scale)
                or c[f"opReleaseCurve{i}"] != 1):
            return bound
        cutoff = release_fraction(gain, c[f"opVelocity{i}"], peak, c[f"opLevel{i}"])
        lane = lanes.get(f"opRelease{i}")
        length = (moving_release(lane, off, tempo, scale, cutoff, bound) if lane
                  else scale*c[f"opRelease{i}"]*cutoff)
        longest = max(longest, length + .001)
    return min(bound, longest)


class DriftBanks:
    """Four oscillators share a clock that sleeps when the bank is quiet."""

    def __init__(self, device, rate, release):
        self.rate = rate
        self.release = release
        self.count = device["voices"]
        controls = device["controls"]
        self.envelope = None if device.get("automation") else controls
        self.tune = controls.get("transpose", 0) + controls.get("tune", 0)
        # Isolated voices with moving pitch integrate phase in the DSP.
        self.fixed = self.envelope is not None and not any(
            controls.get(k) for k in ("pitchMod1", "pitchMod2", "driftDepth", "midiBend"))
        self.index = 0
        self.clocks = {}
        self.oscillators = {}
        self.keys = {}

    def release_time(self, duration):
        c = self.envelope
        if c is None:
            return self.release
        # A reused oscillator wakes at the -60 dB sleep threshold.
        if duration < c["attack"]:
            start = .001 if self.index in self.oscillators else 0
            level = start + (1-start)*duration/c["attack"]
        else:
            decay = (duration - c["attack"]) / max(1e-9, c["decay"])
            level = c["sustain"] + (1-c["sustain"])*.001**decay
        return min(self.release, c["release"] * (1 + math.log10(max(.001, level))/3))

    def strike(self, key, begin, end, slots, repeat):
        overlapping = any(s and s[-1].free > begin for s in slots)
        resume = overlapping or len(slots) > 1 or (self.fixed and bool(self.oscillators))
        if repeat:
            self.index = self.keys[key]
        elif overlapping:
            self.index = (self.index + 1) % self.count
        self.keys[key] = self.index
        bank = self.index // 4
        origin, stop = self.clocks.get(bank, (begin, begin))
        origin += max(0, begin-stop)
        # Live's -60 dB crossing is about 43 ppm later than the nominal
        # release. The bank stops on a half-frame, even between notes.
        release = self.release_time((end-begin)/self.rate)
        sleep = end + math.ceil(2 * self.rate * release * 1.000043) / 2
        self.clocks[bank] = origin, max(stop, sleep)
        # Unused voices run at A4. Recycled voices retain their last pitch
        # until the next strike, including the releases of their neighbours.
        time = (begin-origin) / self.rate
        last, phase, hz = self.oscillators.get(self.index, (0, 0, 440))
        phase = (phase + (time-last)*hz) % 1
        self.oscillators[self.index] = time, phase, midi_hz(key+self.tune)
        return math.ceil(sleep), phase if resume and not repeat else -1


def allocate(device, notes, tempo, rate, release):
    kind = device["kind"]
    if kind not in SCHEDULED_SYNTHS or device.get("mono_schedule") or device.get("drift_voice_mode"):
        return []
    scale = 60 * rate / tempo
    slots = []
    # Native fixed voices can lose attacks once every slot has been used.
    operator = kind == "operator"
    explicit = operator or (kind in FIXED_VOICES and len(notes) > device["voices"])
    analog = kind == "analog"
    retrigger = device.get("retrigger", True)
    banks = None
    ordered = attack_order(notes)
    if kind == "drift":
        release /= 2  # The render tail allows twice the envelope release.
        if not device["controls"].get("polyPhaseReset"):
            banks = DriftBanks(device, rate, release)
            # Live rounds onset and duration independently before adding them.
            ordered = ((k, v, round(s*TIME_TICKS), round(d*TIME_TICKS)) for k, v, s, d in ordered)
            scale /= TIME_TICKS

    def frame(beat):
        return timeline_frame(beat, scale) if operator or banks else round(beat * scale)

    for key, velocity, begin, end in timed_notes(ordered, frame):
        # Native MIDI would quantize the hammer velocity before modulation.
        if kind == "tension" and velocity != int(velocity):
            explicit = True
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
        # Tension strikes on its own clock even when a string changes pitch.
        repeat_key = slot is same and kind in RETRIGGER_IN_PLACE
        previous = slot[-1] if slot else None
        immediate = repeat_key or kind == "tension"
        delayed = previous is not None and previous.free > begin and not immediate
        if immediate and previous and previous.start + 1 < begin <= previous.end:
            slot[-1] = previous._replace(end=begin-1)  # Leave a low gate before the next attack.
        if banks:
            free, phase = banks.strike(key, begin, end, slots, repeat_key)
            explicit |= phase >= 0
        else:
            tail = release_occupancy(device, key, velocity, (end-begin)/rate, release, end/scale, tempo)
            free, phase = end + round(rate*tail), -1
        slot.append(Trigger(key, velocity, begin, end, delayed, free,
                            keep_phase=analog and previous is not None and not delayed, initial_phase=phase))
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
    sounding = False
    for i, note in enumerate(slot):
        start = note.start
        if start >= final:
            break
        stop = min(final, slot[i+1].start) if i+1 < len(slot) else final
        onset = start
        if note.stolen:
            # The old pitch and velocity last exactly until the incoming attack.
            onset = min(start + fade, slot[i-1].free, stop)
            if sounding:
                lanes[:2, start:onset] = lanes[:2, start-1:start]
                lanes[3, start:onset] = 1 - np.arange(onset-start)/fade
        sounding = onset < stop
        if not sounding:
            continue
        lanes[0, onset:stop] = midi_hz(note.pitch)
        lanes[1, onset:stop] = note.velocity / 127
        lanes[2, onset:min(note.end, stop)] = 1
        if drift:
            lanes[4, onset] = note.initial_phase
        if note.keep_phase:
            lanes[2, onset] = 2  # Retrigger the envelopes only.
    return lanes
