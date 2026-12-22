"""Route track MIDI to instruments and resolve channel events on the project clock."""
import math
from bisect import bisect_left

HOST_CONTROLS = {"pitch_bend": "midiBend", "channel_pressure": "midiPressure", "cc1": "midiWheel"}

# Only compile a dynamic input if the patch routes it to a destination.
ROUTES = {
    "midiBend": ("bendRange", "opBendRange", "PitchBendTarget", "opMatrixBend"),
    "midiWheel": ("ModWheelTarget", "opMatrixWheel"),
    "midiPressure": ("ChannelPressureTarget", "opMatrixPressure"),
}
DRIFT_SOURCES = {5: "midiWheel", 6: "midiPressure"}


def apply(patch, notes, lanes, pedal, frames_per_beat):
    """Apply channel messages after chain MIDI effects and note selection."""
    if not lanes:
        return patch, notes
    kind = patch["kind"]
    if kind == "sfizz":  # The plug-in handles pedal messages itself.
        return dict(patch, midi_controllers=lanes), notes
    controls = patch["controls"]
    if pedal:
        # Trigger playback ignores note-off. Holding it would inflate the tail.
        gated = {"simpler": "sample_dsp" in patch, "drum_sampler": controls.get("drumGate"),
                 "impulse_slot": controls.get("gate")}
        if gated.get(kind, True):
            notes = sustain(notes, pedal, frames_per_beat)
    if kind == "sampler":
        inputs = {k: v for k, v in lanes.items() if k in HOST_CONTROLS or k == "cc4"}
        return dict(patch, midi_controllers=inputs), notes

    sources = {DRIFT_SOURCES[i] for i in patch.get("controller_sources", ())}
    inputs = {}
    for key, label in HOST_CONTROLS.items():
        if key not in lanes:
            continue
        if label in sources or any(v and k.startswith(ROUTES[label]) for k, v in controls.items()):
            inputs[label] = lanes[key]
    if inputs:
        patch = dict(patch, automation=patch.get("automation", {}) | inputs)
    return patch, notes


def pedal_releases(points, rate, tempo, end):
    """Pair each pedal-down interval with the frame that releases deferred keys."""
    if not points:
        return ()
    import numpy as np

    frames, levels = midi_controller_events(points, rate, tempo)
    down = levels >= 64/127
    edges = frames[np.diff(down, prepend=False)].tolist()
    if down[-1]:
        edges.append(max(edges[-1], round(end * (60 * rate / tempo))))
    return edges


def sustain(notes, edges, frames_per_beat):
    """Defer key-up after MIDI effects. A new strike takes over a held key."""
    if not edges:
        return notes
    result = list(notes)
    attacks = {}
    for i in range(len(notes)-1, -1, -1):
        key, velocity, start, duration, *extra = notes[i]
        end = start + duration
        # Live processes key-up before a pedal change at the same frame.
        j = bisect_left(edges, round(end * frames_per_beat))
        if j % 2:
            release = min(edges[j] / frames_per_beat, attacks.get(key, math.inf))
            if release > end:
                result[i] = (key, velocity, start, release-start, *extra)
        attacks[key] = start
    return result


def controller_points(points, rate, tempo, *, pitch_bend=False, midi=False):
    """Sample a clip lane, retaining both sides of each step."""
    # The plug-in bend ramp follows a finer clock than built-in controllers.
    step = 96 if midi and pitch_bend else 200
    if not points:
        raise ValueError("empty clip MIDI controller lane")
    low = -1 if pitch_bend else 0
    scale = 60 * rate / tempo
    previous = 0
    start = last = None
    for beat, value in points:
        if not math.isfinite(beat) or beat < previous or not low <= value <= 1:
            raise ValueError("invalid clip MIDI controller automation")
        # MIDI messages and notes share the same first eligible sample.
        frame = math.ceil(round(beat * scale, 8)) if midi else round(beat * scale)
        if start is not None and value != last:
            for offset in range(step, frame - start, step):
                yield start + offset, last + (value - last) * offset / (frame - start)
        yield frame, value
        previous, start, last = beat, frame, value


def midi_controller_events(points, rate, tempo, *, pitch_bend=False):
    """Built-ins retain fractional pressure and wheel values, starting at zero."""
    import numpy as np

    events = {0: 0.}
    previous = 0.
    for frame, value in controller_points(points, rate, tempo, pitch_bend=pitch_bend):
        if pitch_bend:
            value = min(8191, round(value * 8192)) / 8192
        # A step back to the previous value can still restart a pressure ramp.
        if value != previous:
            events[frame] = value
            previous = value
    return np.fromiter(events, dtype=np.int64), np.fromiter(events.values(), dtype=np.float32)


def controller_block(grid):
    # Arbitrary block sizes work. For example, a 44.1 kHz clip can have knots
    # on a 25-frame grid although none of the power-of-two blocks divide it.
    return next(size for size in range(128, 0, -1) if grid % size == 0)
