"""Build project-rate pitch and gate signals for MIDI-controlled effects."""

import math
from itertools import groupby, pairwise

import numpy as np

from .automation import controller_curve
from .performance import midi_controller_events
from .voice_schedule import mono_events


def tuning(kind, midi, notes, bend, rate, tempo):
    """Corpus follows held notes. Shifter glides to the most recent attack."""
    def apply_bend(pitches):
        if bend and midi["bend_range"]:
            events = midi_controller_events(bend, rate, tempo, pitch_bend=True)
            pitches += midi["bend_range"] * controller_curve(events, length=len(pitches))

    last_bend = bend[-1][0] if bend else 0
    if kind == "corpus":
        scale = rate * 60 / tempo
        events = mono_events(notes, lambda beat: round(beat * scale), 0 if midi["high"] else 1)
        frames = max(max(events), round(last_bend * scale)) + 1
        lanes = np.zeros((2, frames), dtype=np.float32)
        pitch = 0
        for start, end in pairwise([*events, frames]):
            note, _ = events[start]
            if note is not None:
                pitch = note[1] - 60
                lanes[1, start:end] = 1
            lanes[0, start:end] = pitch  # Latch the pitch through release.
        apply_bend(lanes[0])
        return lanes

    last = max(notes[-1][2] if notes else 0, last_bend)
    frames = math.ceil((last * 60 / tempo + midi["glide"]) * rate) + 64
    pitches = glide_pitch(notes, rate, tempo, midi["glide"], frames)
    apply_bend(pitches)
    return np.stack((pitches - 60, 440*np.exp2((pitches - 69)/12)))


def glide_pitch(notes, rate, tempo, glide, frames):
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
    # Repeating the same target leaves an unfinished glide running.
    starts = [next(group) for _, group in groupby(sorted(events), key=events.get)]
    pitches = np.empty(frames, dtype=np.float32)
    for start, end in pairwise([*starts, frames]):
        if start >= frames:
            break
        target = events[start]
        length = min(glide_frames, min(end, frames) - start)
        if length:
            origin = float(pitches[start-1]) if start else 60
            ramp = origin + (target-origin)*np.arange(1, length+1)/glide_frames
            pitches[start:start+length] = ramp
        pitches[start+length:end] = target
    return pitches
