"""Resolve clip controller events on Live's project-rate MIDI update clock."""
import math
import numpy as np


def bend_events(points, rate, tempo):
    return midi_controller_events(points, rate, tempo, pitch_bend=True)


def midi_controller_events(points, rate, tempo, *, pitch_bend=False):
    name = "Operator pitch bend" if pitch_bend else "clip MIDI controller"
    if not points:
        raise ValueError(f"{name} has an empty lane")
    beats, values = np.asarray(points, dtype=float).T
    if (not np.isfinite(beats).all() or not np.isfinite(values).all() or beats[0] < 0
            or np.any(np.diff(beats) < 0) or values.min() < (-1 if pitch_bend else 0)
            or values.max() > 1):
        raise ValueError(f"invalid {name} automation")
    scale, upper = (8192, 8191) if pitch_bend else (127, 127)
    knots = np.rint(beats * (60 * rate / tempo)).astype(np.int64)
    frames, levels = [], []
    def append(frame, setting):
        level = min(upper, round(float(setting)*scale)) / scale
        if frames and frame == frames[-1]:
            levels[-1] = level
        elif not levels or level != levels[-1]:
            frames.append(int(frame))
            levels.append(level)

    for frame, setting in controller_points(knots, values):
        append(frame, setting)
    return np.asarray(frames), np.asarray(levels, dtype=np.float32)


def controller_points(knots, values):
    """Interpolate on the 200-frame MIDI update grid and retain exact knots."""
    for i, (frame, setting) in enumerate(zip(knots, values, strict=True)):
        yield frame, setting
        if i + 1 < len(knots) and setting != values[i + 1]:
            length = knots[i + 1] - frame
            for offset in range(200, length, 200):
                yield frame + offset, setting + (values[i + 1] - setting) * offset / length


def controller_block(events):
    # Arbitrary block sizes work. For example, a 44.1 kHz clip can have knots
    # on a 25-frame grid although none of the power-of-two blocks divide it.
    grid = math.gcd(*map(int,events))
    return next(size for size in range(128,0,-1) if grid % size == 0)
