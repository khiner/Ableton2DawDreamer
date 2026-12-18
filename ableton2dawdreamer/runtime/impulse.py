"""Impulse pad playback. Each strike captures its own modulation values."""
import math
from itertools import pairwise

import numpy as np
import soundfile as sf

from .audio_clips import timeline_frame
from .automation import control_updates, envelope_positions


# Ladder pole coefficients measured at intervals of 0.05 cycles per sample.
LADDER = (.0015, .27, .4802, .6495, .7906, .9018, .9979, 1.0765, 1.1156, 1.1378)


def cycle(channel, width, first):
    """Find a rising zero crossing that best continues the left channel."""
    if len(channel) <= width:
        return len(channel)
    block = channel[:2*width]
    if len(block) < 2*width:
        block = np.pad(block, (0, 2*width-len(block)))

    candidates = block[first:width+2]
    crossings = np.flatnonzero((candidates[:-1] < 0) & (candidates[1:] >= 0))
    if not len(crossings):
        return width
    # Squared distance without the constant reference energy.
    search = block[first:]
    energy = np.r_[0., np.cumsum(search**2)]
    scores = (energy[width:] - energy[:-width] - 2*np.correlate(search, block[:width]))[crossings]
    # Periodic signals can have several equally good continuations.
    best = crossings[scores <= scores.min() + 1e-10*energy[-1]]
    return first + int(best[-1])


def long_grains(channel, width, ratio):
    """Keep the first 40 ms intact, then repeat or skip complete cycles."""
    size = len(channel)
    pos = cycle(channel, width, 1)
    while pos < min(size, 4*width/3):
        pos += cycle(channel[pos:], width, width//2)
    yield 0, pos
    if pos == size:
        return
    # Distribute the remaining source cycles over the requested duration.
    attack = pos
    scale = (size*ratio-attack)/(size-attack)
    played = 0
    while pos < size:
        lag = cycle(channel[pos:], width, width//2)
        while played == 0 or played < (pos+lag-attack)*scale:
            yield pos, lag
            played += lag
        pos += lag


def short_grains(size, width, ratio, rng):
    """Scatter the splice times while advancing at the stretched rate."""
    played = 0
    while played < size*ratio:
        pos = int(played/ratio)
        lag = min(size-pos, int(width*rng.uniform(.5, 1.5)))
        if lag < 1:
            break
        yield pos, lag
        played += lag


def playback(source, sr, rate, start, pitch, count, stretch=0, short=False, rng=None):
    """Crossfade the old and new read heads on a common stereo clock."""
    step = sr/rate * 2**(pitch/12)
    size = len(source)-start
    if not stretch and step == 1 and start == int(start):
        return source[int(start):int(start)+count].copy()

    def read(position, frames):
        t = start + position + step*frames
        i = np.minimum(t.astype(int), len(source)-1)
        a, b = source[i], source[np.minimum(i+1, len(source)-1)]
        return (a + (b-a)*(t-i)[:, None])*(t < len(source))[:, None]

    width = max(2, round(.03*sr))
    if not stretch and ((1/step).is_integer() or count*step <= width):
        return read(0, np.arange(min(count, math.ceil(size/step))))

    ratio = 8**stretch
    channel = source[int(start):, 0]
    spans = (short_grains(len(channel), width, ratio, rng) if short else
             long_grains(channel, width, ratio))
    # Allow for the protected attack and the final partial splice.
    count = min(count, math.ceil((size*ratio+5*width)/step)+1)
    out = np.empty((count, 2))
    at = prev = fade = 0
    # At unity tuning the measured post-attack hops truncate using the
    # single-precision rate ratio. Keep interpolation in source time.
    clock = step if pitch else float(np.float32(step))
    for pos, lag in spans:
        hop = max(1, int(lag/(clock if at else step)))
        target = out[at:at+hop]
        frames = np.arange(len(target))
        target[:] = read(pos, frames)
        overlap = int(.33*hop)
        if at and overlap:
            fade = fade or int(.33*lag)
            f = frames[:overlap]
            # A repeated final grain fades in from silence once the outgoing
            # head has passed the last sample, even by a fractional frame.
            old = read(prev, f) if prev <= size-1 else 0
            target[:overlap] += (old-target[:overlap])*(1-f/overlap)[:, None]
        at += len(target)
        if at == count:
            return out
        prev = pos + hop*step

    # Skipping the final cycle leaves the preceding read head to fade out.
    if prev < size and fade:
        n = min(fade, count-at, math.ceil((size-prev)/step))
        f = np.arange(n)
        out[at:at+n] = read(prev, f)*(1-f/fade)[:, None]
        at += n
    return out[:at]


def filter_audio(audio, mode, hz, q, rate, limit):
    from scipy.signal import lfilter

    # The saved frequency is one octave below the measured cutoff.
    frequency = min(18500, max(30, 2*hz))/rate
    q = max(.3, q)

    def filtered(b, a, highpass=None):
        # The four high-pass stages can keep ringing after the low-pass
        # feedback loop is quiet, especially near Nyquist.
        radius = np.max(np.abs(np.roots(a)))
        tail = 20/(1-radius)
        if highpass is not None:
            tail += 26/(1-abs(1-highpass))
        ring = min(limit-len(audio), math.ceil(tail))
        return lfilter(b, a, np.pad(audio, ((0, ring), (0, 0))), axis=0)

    if mode in (1, 3, 5):
        # Four equal low-pass stages with one sample of delay in the feedback loop.
        # Each stage has transfer (f/1.3) (1 + .3 z^-1) / (1 - (1-f) z^-1).
        f = np.interp(20*frequency, range(len(LADDER)), LADDER)
        numerator = (f/1.3)**4 * np.array([1, 1.2, .54, .108, .0081])
        denominator = np.r_[np.poly([1-f]*4), 0.]
        resonance = .216 + .28*q
        feedback = 1/resonance if mode == 3 else resonance
        denominator[1:] += 1.015365 * feedback * (1-.1227*f**4) * numerator
        gain = 1.002374
        if mode == 1:
            return gain*(1+resonance)*filtered(numerator, denominator)

        # The band and high outputs share a four-stage DC rejection filter.
        pole = 3*frequency if mode == 3 else min(4.8*frequency, .1+3.8*frequency)
        low = filtered(numerator, denominator, pole)
        high = np.zeros_like(low)
        high[1:] = low[:-1] * (10 if mode == 3 else -10*resonance)
        if mode == 5:
            high[:len(audio)] += audio
        for _ in range(4):
            high = lfilter([1-pole/2, pole/2-1], [1, pole-1], high, axis=0)
        return gain*high

    w = 2*math.pi*frequency
    c, s = math.cos(w), math.sin(w)
    alpha = s/(2*q)
    if mode == 0:
        b = (1-c)*np.array([.5, 1, .5])
    elif mode == 2:  # Bandwidth in octaves.
        alpha = s*math.sinh(math.log(2)*w/(2*q*s))
        b = (q+.7)*alpha*np.array([1, 0, -1])
    elif mode == 4:
        b = (1+c)*np.array([.5, -1, .5])
    else:
        alpha *= 4
        b = [1+alpha/16, -2*c, 1-alpha/16]
    return filtered(b, [1+alpha, -2*c, 1-alpha])


def strike(source, sr, rate, c, velocity, held, rng, limit):
    v = (velocity-64)/64

    def modulate(key, base=0):
        return base + c[key+"Vel"]*v + c[key+"Random"]*rng.uniform(-1, 1)

    pitch = c["transpose"] + c["pitch"] + 12.8*modulate("pitch")
    stretch = np.clip(c["time"] + c["stretch"] + c["stretchVel"]*v, -1, 1)
    decay = .001*c["decay"] * (1 + max(c["time"], c["time"]/2))
    sustain = held if c["gate"] else 0
    length = min(limit, math.ceil((sustain + decay)*rate))
    start = .001*c["start"]*sr
    if start >= len(source) or length <= 0:
        return np.empty((0, 2))
    audio = playback(source, sr, rate, start, pitch, length, stretch, c["shortGrains"], rng)
    # Soft fades the source into the saturator. Decay controls the filtered output.
    if c["soft"]:
        fade = min(len(audio), rate//50)
        audio[:fade] *= np.arange(fade)[:, None] * (50/rate)
    if "drive" in c:
        driven = audio * (10**(c["drive"]/20) / math.sqrt(2))
        audio = np.sin(np.clip(driven, -1, 1)*(math.pi/2))
    if "filter" in c:
        hz = c["hz"] * 2**(5*modulate("filter"))
        audio = filter_audio(audio, c["filter"], hz, c["q"], rate, length)
    elapsed = np.maximum(0, np.arange(1, len(audio)+1) - sustain*rate)
    audio *= (1 - 9.721/(decay*rate))**elapsed[:, None]
    pan = modulate("pan", c["pan"])
    angle = (1+np.clip(pan, -1, 1))*math.pi/4
    db = c["gain"] + c["volume"] + .4*(velocity-70)*c["volumeVel"]
    return audio * (10**(db/20)*np.array([math.cos(angle), math.sin(angle)]))


def render(patch, root, notes, seconds_per_beat, rate, seed, limit):
    source, sr = sf.read(root / patch["sample"], start=patch["start"], stop=patch["end"], always_2d=True)
    source = np.broadcast_to(source, (len(source), 2))
    rng = np.random.default_rng(seed)
    starts = np.array([note[2] for note in notes])
    controls = patch["controls"].copy()
    lanes = {}
    master = None
    for key, points in patch.get("automation", {}).items():
        if key == "gain":
            # Global Volume acts on sounding hits. Pad volume is latched at the strike.
            master = control_updates(points, rate, 60/seconds_per_beat)
            controls["gain"] = 0
            continue
        beats, values = np.array([point[:2] for point in points]).T
        positions = envelope_positions(beats, points, starts)
        if key in ("hz", "q", "decay") and np.all(values > 0):
            lanes[key] = np.exp(np.interp(positions, beats, np.log(values)))
        else:
            lanes[key] = np.interp(positions, beats, values)

    # A pad is monophonic. Each hit ends at the next onset or the render limit.
    stop = math.ceil(limit*rate) if limit is not None else math.inf
    onsets = [timeline_frame(float(beat), seconds_per_beat*rate) for beat in starts]
    onsets.append(stop)
    pieces = []
    end = 1
    for i, (at, retrigger) in enumerate(pairwise(onsets)):
        if at >= stop:
            break
        _, velocity, _, duration = notes[i]
        controls.update((key, values[i]) for key, values in lanes.items())
        held = duration*seconds_per_beat
        audio = strike(source, sr, rate, controls, velocity, held, rng, min(stop, retrigger)-at)
        pieces.append((at, audio))
        end = at + len(audio)
    output = np.zeros((2, max(1, end)), dtype=np.float32)
    for at, audio in pieces:
        output[:, at:at+len(audio)] = audio.T
    if master is not None:
        frames, db = master
        # Extend the final target through the pad tail.
        output *= 10**(db[frames.searchsorted(np.arange(end), side="right")-1]/20)
    return output
