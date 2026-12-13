"""Specialize the normal modes once per saved acoustic body."""
import math

from . import patch_source
from .midi import CLIP_CONTROLLERS


def knob(x):
    """Map Live's midpoint detent to the continuous control scale."""
    return min(128*x, 1+126*x)/127


def modes(shape, quality, aspect_ratio):
    """Return frequency ratios and mode numbers along the struck surface."""
    count = (4, 16, 30, 70)[quality]
    if shape in (3, 4):
        # Rectangular membrane (linear dispersion) or plate (quadratic).
        aspect = 20 ** knob(aspect_ratio)
        pairs = sorted((x*x + (aspect*y)**2, x, y)
                       for x in range(1, count+1) for y in range(1, math.isqrt(count)+1))
        for square, x, y in pairs[:count]:
            yield (square / (1+aspect**2)) ** (.5 if shape == 3 else 1), x, y
    else:
        # A free beam has cosh(k) cos(k) = 1. Live uses the first three
        # roots rounded to three decimals, then half-integer multiples of pi.
        bar = (1, 3.96, 10.669, 19.17, 27.005)
        for n in range(1, count+1):
            if shape == 2:
                ratio = n
            elif shape == 1 and n <= len(bar):
                ratio = bar[n-1]
            else:
                k = (4.730, 7.853, 10.996)[n-1] if n <= 3 else math.pi*(n+.5)
                ratio = (k/4.730)**2 * (2 if shape == 1 else 1)
            yield ratio, n, 0


def source(kind, controls, automation=None, *, midi=False, explicit=False):
    """Compile away unused models, routes and quality levels before synthesis."""
    if kind == "collision":
        controls = controls | dict.fromkeys(CLIP_CONTROLLERS, 0)
    definitions = []
    suffixes = ("",) if kind == "corpus" else ("1", "2")
    for suffix in suffixes:
        index = f"({suffix})" if suffix else ""
        prefix = suffix + "," if suffix else ""
        shape = controls["shape"+suffix]
        if shape >= 5:
            continue
        partials = list(modes(shape, controls["quality"+suffix], controls["ratio"+suffix]))
        definitions.append(f"count{index} = {len(partials)};")
        for i, (mult, x, y) in enumerate(partials):
            definitions.append(f"geometry({prefix}{i}) = {mult},{x},{y};")
    program = patch_source(kind, controls, automation or (), definitions)
    if kind == "corpus":
        program += "process = corpus;" if midi else "process(l,r) = corpus(l,r,0,1);"
    elif explicit:
        program += "process(f,v,g,a) = voice(f,v,g) : *(a),*(a);"
    else:
        program += """process = voice(hslider("freq",440,1,24000,.01),
                                   hslider("gain",1,0,1,.001),button("gate"));
                      effect = _,_;"""
    return program


def decay_scale(decay, shape):
    """Multiplier on the nominal 1/162 second decay time in physical.lib."""
    return (2 if shape == 5 else 1) * 700**knob(decay)


def ringout(decay, shape):
    """Allow at least 140 dB of attenuation before ending the render."""
    return .15 + .11 * decay_scale(decay, shape)


def collision_tail(c, note=None):
    """Bound the export tail, or estimate the active interval for a single strike."""
    noise = .005 * 2000**c["noiseRelease"] if c["noiseOn"] else 0
    if note is not None:
        key, velocity, held = note
        if noise:  # Continuous excitation keeps the body active until note-off.
            return held + collision_tail(c)
    durations = []
    for i in ("1", "2"):
        if not c["enabled"+i]:
            continue
        k, v = c["keyDecay"+i], c["velDecay"+i]
        offset = ((key-60)*k + (velocity-68)*v)/635 if note is not None else (abs(k)+abs(v))/5
        decay = min(1, max(0, c["decay"+i] + offset))
        release = decay * (1-c["release"+i])
        shape = c["shape"+i]
        if note is not None:
            # At note-off, finish the remaining fraction of the 70 dB decay
            # at the faster release rate.
            sustain = (8/162) * decay_scale(decay, shape)
            elapsed = min(held, sustain)
            remaining = 1 - elapsed/sustain
            durations.append(elapsed + remaining*((8/162)*decay_scale(release, shape)))
        else:
            durations.append(ringout(release, shape))
    return noise + (max(durations, default=0) if c["parallel"] else sum(durations))


def collision_notes(notes, rate, tempo, controls):
    """Snap strikes to the instrument clock, which pauses across idle blocks."""
    frames_per_beat = 60 * rate / tempo
    tick = round(rate / 1000)
    block = 512
    origin = 16
    active_until = 0
    result = []
    for pitch, velocity, beat, duration in sorted(notes, key=lambda n: n[2]):
        frame = math.ceil(round(beat * frames_per_beat, 8))
        start = frame // block * block
        origin += max(0, start - active_until)
        snapped = frame - (frame - origin) % tick
        # A note cannot start during a block already delivered by the host.
        if snapped < start:
            snapped += tick
        result.append((pitch, velocity, snapped / frames_per_beat, duration))
        # Live continues processing for roughly 90 ms and a final export block.
        seconds = collision_tail(controls, (pitch, velocity, duration*60/tempo))
        end = snapped + rate*(seconds + .09)
        active_until = max(active_until, (math.ceil(end / block) + 1)*block)
    return result
