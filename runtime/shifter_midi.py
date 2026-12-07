"""Build project-rate Shifter tuning from arrangement MIDI and pitch wheel."""

import math

import numpy as np

if __package__:
    from .operator_controllers import bend_events
else:
    from operator_controllers import bend_events


def tuning(notes, bend, rate, tempo, *, glide, bend_range, frames):
    scale = 60 * rate / tempo
    # Note-on changes the target even during a preceding note's release.
    events = {0: 60}
    block = 32
    # The effective glide interpolator starts on Live's output-rate control grid.
    grid = 14 if rate == 44100 else 31
    glide_frames = max(0, (math.floor(glide * rate / block)-1)*block)
    for pitch, _, start, _ in notes:
        frame = round(start * scale)
        if glide_frames:
            frame += (grid-frame-1) % block + 1
            if rate == 44100 and frame - round(start * scale) < block//2:
                frame += block
        events[frame] = pitch
    starts = sorted(events)
    pitches = np.empty(frames, dtype=np.float32)
    current = start_pitch = target = 60
    elapsed = glide_frames
    for start, end in zip(starts, [*starts[1:], frames], strict=True):
        if start >= frames:
            break
        end = min(end, frames)
        if target != events[start]:
            start_pitch, target = current, events[start]
            elapsed = 0
        end_glide = min(end, start + max(0, glide_frames-elapsed))
        if end_glide > start:
            positions = np.arange(elapsed+1, elapsed+1+end_glide-start)
            pitches[start:end_glide] = start_pitch + (target-start_pitch)*positions/glide_frames
            elapsed += end_glide-start
            current = float(pitches[end_glide-1])
        if end > end_glide:
            pitches[end_glide:end] = target
            current = target
    if bend and bend_range:
        changes, levels = bend_events(bend, rate, tempo)
        index = np.searchsorted(changes, np.arange(frames), side="right") - 1
        pitches += bend_range * np.where(index >= 0, levels[index], 0)
    return np.stack((pitches - 60, 440*np.exp2((pitches - 69)/12)))


def buffer_frames(notes, bend, rate, tempo, glide):
    last_beat = max(notes[-1][2] if notes else 0, bend[-1][0] if bend else 0)
    return math.ceil((last_beat * 60 / tempo + glide)*rate) + 64
