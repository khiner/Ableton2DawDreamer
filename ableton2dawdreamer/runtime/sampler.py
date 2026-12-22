"""Render Sampler as a bank of voices sharing a multisample map."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
from random import Random

import numpy as np
import soundfile as sf

from .automation import controller_curve, sample_lane, smooth_lane
from .midi import attack_order
from .performance import midi_controller_events
from .instruments import sample_envelope_scale
from .zones import zone_gain
from .voice_schedule import mono_events


@dataclass
class Hit:
    key: int
    velocity: float
    start: int
    off: int
    release: float
    slides: list
    expression: list
    stop: int = 0
    stolen: int | None = None


def strikes(patch, notes, frames_per_beat):
    def frame(beat):
        return math.ceil(beat * frames_per_beat - 1e-8)

    notes = attack_order(notes)
    if patch["glide"] == 2:
        # Last-note priority. Returning to a held key continues the same read head.
        current = None
        for time, (target, legato) in mono_events([n[:4] for n in notes], frame, 2).items():
            if current and (not target or not legato):
                current.off = time
                yield current
                current = None
            if target:
                i, key, velocity = target
                if current is None:
                    current = Hit(key, velocity, time, time, notes[i][4], [], [])
                elif key != current.slides[-1][1]:
                    current.release = notes[i][4]
                current.slides.append((time, key))
                lanes = notes[i][6] if len(notes[i]) > 6 else {}
                if lanes or current.expression:
                    current.expression.append((time, frame(notes[i][2]), lanes))
        return

    previous = None
    for key, velocity, beat, length, release, *context in notes:
        start = frame(beat)
        end = max(start+1, frame(beat + length))
        slides = [(start, key)]
        if patch["glide"] and previous and previous.off > start:
            slides.insert(0, (start, previous.key))
        expression = [(start, start, context[1])] if len(context) > 1 else []
        previous = Hit(key, velocity, start, end, release, slides, expression)
        yield previous


def glide(hit, frames, duration):
    if len(hit.slides) == 1:
        return hit.key
    pitch = np.full(len(frames), hit.slides[0][1], dtype=float)
    for start, target in hit.slides[1:]:
        i = max(0, start - hit.start) + 16
        if i < len(pitch):
            end = min(len(pitch), i + duration)
            pitch[i:end] = pitch[i] + (target-pitch[i])*np.arange(end-i)/duration
            pitch[end:] = target
    return pitch


def select_layers(patch, hit, selector, counters, rng, frames_per_beat):
    """Cycle matching layers while their zone remains active across strikes."""
    zones = defaultdict(list)
    for layer in patch["sample_layers"]:
        zone = []
        gain = 1.
        for label, position in (("keys", hit.key + patch["key_shift"]),
                                ("velocities", int(hit.velocity)), ("selector", selector)):
            bounds = layer.get(label)
            if bounds is None:
                continue
            weight = zone_gain(bounds, position)
            gain *= math.sin(weight*math.pi/2) if patch["power"] else weight
            if not gain:
                break
            zone.append((label, *bounds))
        else:
            zones[tuple(zone)].append((layer, gain))

    # Live restarts the sequence on re-entry, including after a change
    # of velocity layer. Overlapping zones keep independent positions.
    for inactive in counters.keys() - zones.keys():
        del counters[inactive]
    for zone, choices in zones.items():
        if "round_robin" not in patch or len(choices) == 1:
            yield from choices
            continue
        count = len(choices)
        mode = patch["round_robin"]
        reset = patch["reset_beats"] * frames_per_beat
        period = int(hit.start // reset) if reset else 0
        last_period, index = counters.get(zone, (period, None))
        if period != last_period:
            index = None
        if mode < 2:
            step = 1 if mode == 0 else -1
            index = (0 if mode == 0 else count-1) if index is None else (index + step) % count
        elif mode == 2 and index is not None:
            index = (index + 1 + rng.randrange(count-1)) % count
        else:
            index = rng.randrange(count)
        counters[zone] = period, index
        yield choices[index]


def stages(env, hit, scale, rate, scale_attack):
    scale *= sample_envelope_scale(env["velocity"], hit.velocity)
    attack = env["attack"] * (scale if scale_attack else 1)
    return tuple(max(1, round(t*rate)) for t in (attack, scale*env["decay"], scale*env["release"]))


def curve(t, slope, depth):
    t = np.clip(t, 0, 1)
    if not slope:
        return t
    k = -math.copysign(depth, slope)
    return (1-abs(slope))*t + abs(slope)*np.expm1(k*t)/math.expm1(k)


def envelope(env, hit, scale, rate, scale_attack, frames, block=1):
    a, d, r = stages(env, hit, scale, rate, scale_attack)
    if block > 1:
        a, d, r = (math.ceil(t/block)*block for t in (a, d, r))
    initial, peak, hold, final = env["levels"]
    mode = env["mode"]
    off = a+d if mode == 4 else hit.off-hit.start
    if block > 1 and mode != 4:
        off = (hit.off//block-hit.start//block+1)*block
    t = frames
    if mode == 1:
        back = max(1, round(env["loop"]*rate*scale*sample_envelope_scale(env["velocity"], hit.velocity)))
        t = frames % (a+d+back)
    elif mode in (2, 3):
        period = env["period"]*rate
        first = period if mode == 2 else (round(hit.start/period)+1)*period-hit.start
        t = np.where(frames < round(first), frames, (frames-first+.5) % period - .5)
        # A beat repeat attacks from the preceding level.
        prior = peak + (hold-peak)*curve((period-a)/d, env["decaySlope"], 8.75)
        initial = np.where(frames < round(first), initial, prior)
    level = initial + (peak-initial)*curve(t/a, env["attackSlope"], 10)
    level += (hold-peak)*curve((t-a)/d, env["decaySlope"], 8.75)
    if mode == 1:
        level += (initial-hold)*np.maximum(0, (t-a-d)/back)
    if off < len(frames):
        begin = level[max(0, off-1)]
        level[off:] = begin + (final-begin)*curve((frames[off:]-off)/r, env["releaseSlope"], 9.17)
    return level


def lfo_wave(lfo, hit, frames, rate, scale, seed, side):
    speed = lfo["rate"]*2**((hit.key-60)/12*lfo["key"] + side*lfo["spin"]/100) * scale
    start = 0 if lfo["retrigger"] else hit.start*lfo["rate"]/rate
    phase = start + (lfo["offset"] + side*lfo["phase"]/2) % 1
    cycles = phase + (np.cumsum(speed) if np.ndim(speed) else frames*speed)/rate
    x = cycles % 1
    shape = lfo["wave"]
    if shape == 0:
        wave = np.sin(2*np.pi*x)
    elif shape == 1:
        wave = np.where(x < .5, 1., -1.)
    elif shape == 2:
        wave = 1-4*abs(x-.5)
    elif shape in (3, 4):
        wave = (1-2*x) * (1 if shape == 3 else -1)
    else:
        # Sample and hold draws twice per cycle. Smooth damps each new draw,
        # leaving the value constant between updates.
        from scipy.signal import lfilter
        steps = (2*cycles).astype(int)
        rng = np.random.default_rng(seed)
        alpha = (1-.9775*lfo["smooth"])*44100/rate
        alpha /= 1+alpha
        # For free-running voices skip old draws once their contribution
        # has fallen below double precision.
        skip = max(0, steps[0]-math.ceil(-36/math.log1p(-alpha)))
        rng.bit_generator.advance(int(skip))
        steps -= skip
        draws = rng.uniform(-1, 1, steps[-1]+1)
        values, _ = lfilter([alpha], [1., alpha-1], draws, zi=[(1-alpha)*draws[0]])
        wave = values[steps]
    return wave*np.minimum(1, frames/max(1, rate*lfo["attack"]))


def delayed(signal, frames):
    """Control-rate pitch changes reach the playback head after the gain controls."""
    return signal[np.maximum(0, np.arange(len(signal))-frames)]


def modulation(patch, hit, sources, frames=None, rate=None, env=None, side=0, seed=0):
    """Accumulate pitch and pan offsets. Unipolar level controls multiply."""
    c = patch["controls"]
    mod = defaultdict(float, volume=1., osc_volume=1.)

    def route(source, value):
        for target, depth, port in patch["matrix"].get(source, ()):
            if source in ("lfo2", "lfo3"):
                depth = depth * (1+mod[source+"_"+port])
            if target in ("volume", "osc_volume"):
                mod[target] *= 1-abs(depth)/2+value*depth/2
                continue
            amount = value
            if target in ("pitch", "sample_pitch", "osc_pitch") and np.ndim(value):
                if source+"_pitch" in sources:
                    amount = sources[source+"_pitch"]
                elif source in ("aux", "channel_pressure"):
                    amount = delayed(value, 23)
                elif source in ("lfo2", "lfo3"):
                    amount = delayed(value, round(rate*.00092))
            if (target in ("selector", "offset", "loop_start", "loop_length", "release_start")
                    or source in ("cc1", "cc4", "channel_pressure", "slide", "aux") and target != "pan"):
                amount = (amount+1)/2
            mod[target] += amount * depth

    for name, value in sources.items():
        route(name, value)
    if frames is not None:
        if "aux" in c:
            route("aux", 2*env(c["aux"])-1)
        for index, key in enumerate(("lfo3", "lfo2", "lfo")):
            if key in c:
                scale = np.exp2(4*np.clip(mod[key+"_rate"], -1, 1))
                stream = seed if c[key]["retrigger"] else 0
                wave = lfo_wave(c[key], hit, frames, rate, scale, stream+index, side)
                if key == "lfo":
                    mod["lfo"] = wave
                else:
                    route(key, wave)
    return mod


@lru_cache
def harmonics(shape):
    """Normalize the peak of the full waveform before culling inaudible partials."""
    if shape == 19:
        partials = [(n, (-1)**(n//2)/n**2) for n in range(1, 16, 2)]
    else:
        count = (3, 4, 6, 8, 16, 32, 64)[(shape-3)%8]
        numbers = range(1, count+1) if shape < 11 else range(1, count*2, 2)
        partials = [(n, 1/n) for n in numbers]
    cycle = 2*np.pi*np.arange(4096)/4096
    peak = max(abs(sum(weight*np.sin(n*cycle) for n, weight in partials)))
    return [(n, weight/peak) for n, weight in partials]


def oscillator(osc, pitch, hit, frames, rate, env, seed):
    hz = osc["hz"] if osc["fixed"] else 440*np.exp2((pitch-69)/12)*osc["ratio"]
    phase = (np.cumsum(hz) if np.ndim(hz) else (frames+1)*hz)/rate
    shape = osc["wave"]
    if shape < 3:
        wave = np.sin(2*np.pi*phase)
        if shape:
            steps = 2**(4*shape-1)
            wave = np.trunc(wave*steps)/steps
    elif shape == 20:
        wave = np.random.default_rng(seed).uniform(-1, 1, len(frames))
    elif shape == 10:
        wave = 1-2*(phase % 1)
    elif shape == 18:
        wave = np.where(phase % 1 < .5, 1., -1.)
    else:
        wave = np.zeros(len(frames))
        for k, weight in harmonics(shape):
            wave += weight*np.sin(2*np.pi*k*phase)*(k*hz < rate/2)
    level = osc["level"]*10**(.02*osc["sensitivity"]*(hit.velocity-70))
    return wave, level*env(osc["envelope"])


def interpolate(source, position, quality):
    """Interpolate along the first axis with constant end samples."""
    i = np.floor(position).astype(np.int64)

    def sample(offset):
        return source[np.clip(i+offset, 0, len(source)-1)]
    if quality == 0:
        return sample(0)
    t = position-i
    a, b = sample(0), sample(1)
    if quality == 1:
        return a + (b-a)*t
    prev, after = sample(-1), sample(2)
    return a + .5*t*(b-prev+t*(2*prev-5*a+4*b-after+t*(3*(a-b)+after-prev)))


def read_sample(source, layer, c, mod, distance, off, displacement):
    """A release loop takes over at note-off, keeping the current read position."""
    begin, end = layer["start"], layer["end"]
    if c["reverse"]:
        source = source[::-1]
    pos = begin + distance + np.clip(mod["offset"], 0, 1)*(end-begin-1)

    def read(p):
        return interpolate(source, p+displacement, c["interpolation"])

    if "sustain_loop" not in layer:
        return read(pos) * (pos < end)
    mix = np.zeros_like(pos)
    other = pos.copy()

    def geometry(loop, section, start, length=0.):
        # Both endpoints are playable. A ping-pong loop visits each twice.
        stop = loop["end"]
        lo = np.clip(loop["start"] + start*stop, 0, stop-1)
        width = np.clip(stop-lo + length*stop, 1, stop)
        elapsed = pos[section]-stop
        elapsed += np.maximum(0, elapsed)*(2**(loop["detune"]/1200)-1)
        backward = (loop["mode"] == 2) & (elapsed >= 0) & ((elapsed // width % 2) == 0)
        remain = np.where(elapsed < 0, -elapsed, width-elapsed % width)
        return width, backward, remain, np.minimum(loop["fade"], width/2)

    def wrap(loop, section, start, length=0.):
        width, backward, remain, fade = geometry(loop, section, start, length)
        stop = loop["end"]
        lo = stop-width
        # A ping-pong crossfade advances the returning head by the overlap.
        pos[section] = np.where(backward, lo+remain-fade-1, stop-remain)
        if np.any(fade):
            mix[section] = np.clip(1-remain/np.maximum(1, fade), 0, 1)
            other[section] = (np.where(backward, lo-remain, stop+remain-fade-1)
                              if loop["mode"] == 2 else lo-remain)

    def control(name, section):
        value = mod[name]
        return value[section] if np.ndim(value) else value

    loop = layer["sustain_loop"]
    cut = off if "release_loop" in layer else len(pos)
    origin = None
    if 0 < cut < len(pos):
        # Finish a crossfade or backward leg before releasing forward.
        i = cut-1
        width, backward, remain, fade = geometry(loop, i, control("loop_start", i), control("loop_length", i))
        if backward or remain <= fade:
            if not backward and loop["mode"] == 2:
                remain += width
            turn = distance[i]+remain/2**(loop["detune"]/1200)
            origin = loop["end"]-width-turn
            cut = np.searchsorted(distance, turn)
    sustain = slice(0, cut)
    wrap(loop, sustain, control("loop_start", sustain), control("loop_length", sustain))
    if 0 < cut < len(pos):
        if origin is None:
            origin = pos[cut-1]-distance[cut-1]
        pos[cut:] = origin+distance[cut:]
        if release := layer["release_loop"]:
            tail = slice(cut, None)
            wrap(release, tail, control("release_start", tail))
    audio = read(pos)
    if np.any(mix):
        a, b = (np.cos(mix*np.pi/2), np.sin(mix*np.pi/2)) if c["power"] else (1-mix, mix)
        audio = audio*a + read(other)*b
    return audio * (pos < end)


def shaper(x, kind, amount):
    y = x*(1+4*amount)
    if kind == 0:
        knee = .7077
        v = np.clip((abs(y)-knee)/(1-knee), 0, 8)
        soft = 1-(1-knee)*np.exp(-v*(1+v*(.0963-.01*v)))
        wet = np.where(abs(y) > knee, np.sign(y)*soft, y)
    elif kind == 1:
        wet = np.arctan(10*y)/math.atan(10)
    elif kind == 2:
        wet = np.sin(np.pi*y/2)
    else:
        wet = np.floor(8*(1-abs((y+1)%4-2))+.5)/8
    return x + amount*(wet-x)


# Small-signal cutoff, cutoff shift in octaves, damping at low/high
# resonance and under load, input gain, headroom, knee, second pole pair.
# Each circuit's integrators respond differently to sustained drive.
_DRIVEN = {
    # Low pass followed by high pass for each saved circuit.
    1: ((1., -.21, 1.93, 1., .47, 1.09, 2.5, 1.74, 1.44, .79),
        (1., -.23, 2.07, .92, .56, 1.15, 2.43, 1.43, 1.23, .63)),
    2: ((1.1, -1.06, 1.1, 1., .24, 1.06, 2.23, 1.16, 1.75, 1.27),
        (1.04, -.97, 1.08, .63, .86, 1.18, 1.89, 1.34, 2.2, 1.32)),
    3: ((1.11, -.77, .97, .77, .68, 1.18, 1.78, .67, 1.85, 1.5),
        (1.12, -1.55, 1.17, .53, 1.03, 1.34, 1.69, .94, 2.09, .97)),
    4: ((.97, -.08, 1.54, 0., 1.57, 1.45, 1.22, .69, 1.59, .89),
        (.97, .27, 2.57, .83, .9, 1.6, 2.88, 1.95, 1.79, 1.12)),
}


def driven_input(x, c, cutoff, resonance, rate):
    from scipy.signal import lfilter
    fc, shift, low, high, extra, gain, cap, knee, second, trim = _DRIVEN[c["circuit"]][c["filter"]]
    # Estimate internal swing near the cutoff. A bandpass weights the
    # frequencies that load the integrators most strongly.
    band = sections(x, rate, 2, cutoff, 0, [1.])
    pole = math.exp(-1/(rate*.006))

    def power(signal):
        return lfilter([2*(1-pole)], [1, -pole], signal*signal)

    swing = power(band)
    load = swing/(swing+knee*knee)
    r = np.minimum(1, resonance)
    damping = low*(1-r)**2+high*r+extra*load
    level = gain*(trim if c["steep"] else 1.)
    # Match the compression of the fundamental separately from the odd
    # harmonics introduced by the input pair. These remain audible above
    # the cutoff even when the fundamental is filtered out.
    amplitude2 = power(x)
    limit = (1.45, 2.9, 1.25, .8)[c["circuit"]-1]
    y = limit*np.tanh(x/limit)
    y *= level*np.sqrt((1+.62*amplitude2/limit**2)/(1+amplitude2/cap**2))
    return y, cutoff*fc*np.exp2(shift*load), np.maximum(.07, damping), second


def filter_audio(x, c, cutoff, mod, rate):
    resonance = np.clip(c["resonance"]+mod["resonance"], 0, 1.25)
    morph = np.clip(c["morph"]+mod["morph"], 0, 1)
    drive = np.maximum(0, c["drive"]+36*mod["drive"])
    r = np.minimum(.9, resonance)
    damping = (1-r)/(.5+1.5*r)
    second = 1+.5*damping
    if c["circuit"]:
        x = x*np.power(10., drive/20)
        if c["filter"] < 2:
            x, cutoff, damping, second = driven_input(x, c, cutoff, resonance, rate)
        else:
            x = np.tanh(x)
    return sections(x, rate, c["filter"], cutoff, morph, [damping, second] if c["steep"] else [damping])


def sections(x, rate, shape, cutoff, morph, damping):
    """Cascade one or two state-variable sections, updating coefficients every 32 frames."""
    from scipy.signal import lfilter

    controls = (cutoff, morph, *damping)
    step = 32 if any(np.ndim(v) for v in controls) else len(x)
    states = [np.zeros(2) for _ in damping]
    out = np.empty_like(x)
    for i in range(0, len(x), step):
        hz, pos, *poles = (v[i] if np.ndim(v) else v for v in controls)
        g = math.tan(math.pi*min(.49, max(10., hz)/rate))
        lp = np.array([1., 2., 1.])*g*g
        hp = np.array([1., -2., 1.])
        bp = np.array([g, 0., -g])
        taps = (lp, hp, bp, lp+hp)
        if shape == 4:
            index = min(3, int(pos*4))
            fraction = pos*4-index
            choices = (lp, bp, hp, lp+hp, lp)
            num = choices[index]*(1-fraction) + choices[index+1]*fraction
        else:
            num = taps[shape]
        block = x[i:i+step]
        for j, k in enumerate(poles):
            den = [1+g*(g+k), 2*(g*g-1), 1+g*(g-k)]
            block, states[j] = lfilter(num, den, block, zi=states[j])
        out[i:i+step] = block
    return out


def normalized_bend(values):
    # The positive half of the signed MIDI range ends at 8191.
    return np.where(values > 0, np.minimum(1, values*(8192/8191)), values)


def expression_curve(points, pitch, origin, frames_per_beat, age):
    """Sample the note's expression on its own 200-frame MIDI clock."""
    frames = np.rint(np.array([p[0] for p in points])*frames_per_beat).astype(int)
    unit = 8192 if pitch else 127
    ticks = {0: 0.}
    clock = 0
    last = np.max(age)
    for i, (start, (_, level)) in enumerate(zip(frames, points)):
        if start > last:
            break
        ticks[start] = level
        if i+1 < len(points) and level != points[i+1][1]:
            count = (frames[i+1]-start-1)//200
            delta = points[i+1][1]-level
            # Keep a knot when the next control block straddles a tick.
            first = start+(clock-start)%200
            if not start or 0 < first-start < 32:
                clock = start
                first = start+200
            for j in range(count):
                t = first+j*200
                if t > last or t >= frames[i+1]:
                    break
                ticks[t] = level + np.trunc(delta*unit*(j+1)/count)/unit
    grid = np.array(list(ticks))
    values = np.array(list(ticks.values()))
    raw = values[np.maximum(0, grid.searchsorted(age, side="right")-1)]
    if pitch:
        raw = normalized_bend(raw)
    if pitch or last == 0:
        return raw, raw
    grid = ((grid+origin+15)//16)*16-origin+24
    grid[0] = 0
    curve = controller_curve((grid, values), 64)
    return raw, curve[np.minimum(age, len(curve)-1)]


def sources(hit, lanes, frame, frames_per_beat):
    initial = np.ndim(frame) == 0
    frame = np.atleast_1d(frame)
    values = {k: v[np.minimum(frame, len(v)-1)] for k, v in lanes.items()}
    # A released key can uncover a held note. Resume its original clock.
    for i, (start, origin, curves) in enumerate(hit.expression):
        end = hit.expression[i+1][0] if i+1 < len(hit.expression) else None
        span = slice(max(0, start-hit.start), None if end is None else max(0, end-hit.start))
        if not len(frame[span]):
            continue
        for key, points in curves.items():
            raw, smooth = expression_curve(points, key == "note_bend", origin, frames_per_beat, frame[span]-origin)
            if key not in values:
                values[key] = np.zeros(len(frame))
            if key != "note_bend":
                if key+"_pitch" not in values:
                    values[key+"_pitch"] = values[key].copy()
                values[key+"_pitch"][span] = raw
            values[key][span] = smooth
    if initial:
        values = {k: v[0] for k, v in values.items()}
    sources = {"key": (hit.key-64)/63.5, "velocity": (hit.velocity-64)/63.5,
               "release": (hit.release-64)/63.5, "note_bend": values.get("note_bend", 0),
               "pitch_bend": values.get("pitch_bend", 0)}
    for key in ("cc1", "cc4", "channel_pressure", "slide"):
        sources[key] = 2*values.get(key, 0)-1
        if key+"_pitch" in values:
            sources[key+"_pitch"] = 2*values[key+"_pitch"]-1
    return sources


def strike_controls(patch, frame, frames_per_beat):
    """Latch the stage settings once for both voice allocation and envelope playback."""
    controls = patch["controls"].copy()
    for key, points in patch.get("automation", {}).items():
        env, _, field = key.partition(".")
        if not field or env not in controls:
            continue
        if controls[env] is patch["controls"][env]:
            controls[env] = dict(controls[env], levels=list(controls[env]["levels"]))
        value = sample_lane(points, frame, frames_per_beat)
        if field.endswith("Level"):
            index = ("attack", "decay", "sustain", "release").index(field[:-5])
            controls[env]["levels"][index] = value
        else:
            controls[env][field] = value
    return controls


def voice(patch, hit, layers, scale, data, lanes, rate, frames_per_beat, rng):
    frames = np.arange(hit.stop-hit.start)
    c = patch["controls"].copy()
    for key, points in patch.get("automation", {}).items():
        if key == "volume":
            # Two 4 ms averages in dB, centered half a control block late.
            width = round(.004*rate)
            positions = np.arange(-width, len(frames)+width) + hit.start - 16
            db = sample_lane(points, positions, frames_per_beat)
            c[key] = smooth_lane(smooth_lane(db, width), width)[width:-width]
        elif key != "selector" and "." not in key:
            c[key] = sample_lane(points, frames+hit.start, frames_per_beat, log=key == "cutoff")
    if "volume_key" in c:
        c["volume_key"] = np.maximum(0, c["volume_key"])
    controls = sources(hit, lanes, frames+hit.start, frames_per_beat)

    def env(shape):
        return envelope(shape, hit, scale, rate, c["time_attack"], frames)

    off = hit.off-hit.start
    if c["amp"]["mode"] == 4:
        attack, decay, _ = stages(c["amp"], hit, scale, rate, c["time_attack"])
        off = attack + decay
    keys = glide(hit, frames, max(1, round(patch["glide_time"]*rate)))
    base = keys + c["transpose"] + c.get("semitones", 0) + c.get("cents", 0)/100 + controls["pitch_bend"]*c["bend_range"]
    base = base + controls["note_bend"]*c["note_bend_range"]
    amp = env(c["amp"])
    level = c["volume"] + .4*(hit.velocity-70)*c["sensitivity"] + .5*(hit.key-70)*c["volume_key"]
    amp *= np.power(10., level/20)
    panorama = c["pan"] + c["pan_key"]*(hit.key-70)/64 + rng.uniform(-1, 1)*c["pan_random"]
    seed = rng.randrange(2**32)
    for channel, side in enumerate((-1, 1)):
        mod = modulation(patch, hit, controls, frames, rate, env, side, seed)
        lfo = mod["lfo"]
        pitch = base + 24*mod["pitch"] + side*c["spread"]*.001
        if "pitch_env" in c:
            # The pitch envelope advances on the global 16-frame clock.
            tick = np.maximum(0, ((frames+hit.start%16)//16-1)*16)
            depth = envelope(c["pitch_env"], hit, scale, rate, c["time_attack"], frames, 16)
            pitch += depth[tick]*(c["pitch_depth"]+48*mod["pitch_depth"])
        sample_pitch = pitch + 24*mod["sample_pitch"]
        osc_wave = displacement = 0
        if osc := c.get("osc"):
            wave, depth = oscillator(osc, pitch+24*mod["osc_pitch"], hit, frames, rate, env, seed)
            depth *= mod["osc_volume"]
            if osc["am"]:
                osc_wave = depth*(1+wave)
            else:
                displacement = 1024*wave*depth
        if "lfo" in c:
            depth = np.clip(c["lfo_pitch"]+mod["lfo_pitch"], 0, 1)
            sample_pitch += 12*np.log2(1+.5*depth)*delayed(lfo, round(rate*.00092))
        audio = np.zeros(len(frames))
        for layer, gain in layers:
            source, sr = data[layer["sample"]]
            tuning = (sample_pitch-layer["root_key"])*layer["scale"] + layer["transpose"]
            speed = (sr/rate)*np.exp2(tuning/12)
            distance = np.cumsum(speed, dtype=float)-speed if np.ndim(speed) else frames*speed
            pcm = read_sample(source[:, channel], layer, c, mod, distance, off, displacement)
            balance = math.sqrt(2)*math.sin((1+side*layer.get("pan", 0))*math.pi/4)
            audio += pcm * gain * layer["level"] * balance
        audio *= 1-osc_wave
        amount = np.clip(c.get("amount", 0)+mod["shaper"], 0, 1)
        if "shaper" in c and not c["after"]:
            audio = shaper(audio, c["shaper"], amount)
        if "filter" in c:
            octaves = (keys-60)/12*c["filter_key"] + 2*c["filter_vel"]*controls["velocity"]
            octaves += 10*mod["cutoff"] + lfo*(c["lfo_filter"]/12 + 2*mod["lfo_filter"])
            if "filter_env" in c:
                octaves += env(c["filter_env"])*(c["filter_depth"]/12+6*mod["filter_depth"])
            audio = filter_audio(audio, c, c["cutoff"]*np.exp2(octaves), mod, rate)
        if "shaper" in c and c["after"]:
            audio = shaper(audio, c["shaper"], amount)
        pan = panorama + mod["pan"] + lfo*(c.get("lfo_pan", 0)+mod["lfo_pan"])
        balance = math.sqrt(2)*np.sin((1+side*np.clip(pan, -1, 1))*np.pi/4)
        tremolo = 1-.5*(1-lfo)*(c.get("lfo_volume", 0)+mod["lfo_volume"])
        yield audio*amp*balance*mod["volume"]*tremolo


def render(patch, root, notes, seconds_per_beat, rate, limit):
    frames_per_beat = rate*seconds_per_beat
    lanes = {}
    for key, points in patch.get("midi_controllers", {}).items():
        events = midi_controller_events(points, rate, 60/seconds_per_beat, pitch_bend=key == "pitch_bend")
        curve = controller_curve(events, round(.016*rate) if key == "channel_pressure" else 0)
        if key == "pitch_bend":
            curve = normalized_bend(curve.astype(float))
        lanes[key] = curve
    c = patch["controls"]
    selector = patch.get("automation", {}).get("selector")
    counters, data = {}, {}
    rng = Random(patch.get("seed", 0))
    bank = []
    active = []
    fade = round(.001*rate)
    for hit in strikes(patch, notes, frames_per_beat):
        if limit is not None and hit.start >= limit*rate:
            break
        c = strike_controls(patch, hit.start, frames_per_beat)
        initial = sources(hit, lanes, hit.start, frames_per_beat)
        mod = modulation(patch, hit, initial)
        index = sample_lane(selector, hit.start, frames_per_beat) if selector else c["selector"]
        index = np.clip(round(index+127*mod["selector"]), 0, 127)
        layers = list(select_layers(patch, hit, index, counters, rng, frames_per_beat))
        if not layers:
            continue
        scale = 2**(3*(c["time"]+c["time_key"]*(70-hit.key)/64+mod["time"]))
        a, d, r = stages(c["amp"], hit, scale, rate, c["time_attack"])
        for layer, _ in layers:
            path = layer["sample"]
            if path not in data:
                wave, sr = sf.read(root/path, dtype="float32", always_2d=True)
                data[path] = np.broadcast_to(wave, (len(wave), 2)), sr
        active = [old for old in active if old.stop > hit.start]
        victim = next((old for old in active if patch["retrigger"] and old.key == hit.key), None)
        if victim is None and len(active) >= patch["voices"]:
            victim = min(active, key=lambda old: (old.off > hit.start, old.start))
        if victim:
            victim.stolen = hit.start
            victim.stop = min(victim.stop, hit.start+fade)
            active.remove(victim)
            hit.start += fade
            if hit.start >= hit.off and c["amp"]["mode"] != 4:
                continue
        # A fully exponential release frees its voice about three quarters
        # through the nominal time, at roughly -60 dB. A linear one runs out.
        if c["amp"]["releaseSlope"] == 1 and c["amp"]["levels"][-1] <= .001:
            r = max(1, round(.75*r))
        hit.stop = (hit.start+a+d if c["amp"]["mode"] == 4 else hit.off) + r
        # Unmodulated one-shots free their voices when the last layer runs out.
        if (not lanes and not patch.get("automation") and not hit.expression and not patch["matrix"] and not patch["glide"] and "filter" not in c
                and not c.get("pitch_depth") and not c.get("lfo_pitch")
                and not any("sustain_loop" in layer for layer, _ in layers)):
            def duration(layer):
                semitones = (hit.key+c["transpose"]-layer["root_key"])*layer["scale"] + layer["transpose"]
                slowest = semitones - abs(layer["scale"])*c["spread"]*.001
                return (layer["end"]-layer["start"])*rate/data[layer["sample"]][1]*2**(-slowest/12)
            hit.stop = min(hit.stop, hit.start+math.ceil(max(duration(layer) for layer, _ in layers)))
        if limit is not None:
            hit.stop = min(hit.stop, math.ceil(limit*rate))
        active.append(hit)
        bank.append((hit, layers, scale, c))

    # Trimming the render must not change the random pan or noise on earlier voices.
    rng = Random(patch.get("seed", 0))
    result = np.zeros((2, max((hit.stop for hit, _, _, _ in bank), default=1)), dtype=np.float32)
    for hit, layers, scale, c in bank:
        if hit.stop <= hit.start:
            continue
        output = voice(dict(patch, controls=c), hit, layers, scale, data, lanes, rate, frames_per_beat, rng)
        for channel, samples in enumerate(output):
            if hit.stolen is not None:
                count = hit.stop-hit.stolen
                samples[-count:] *= 1-np.arange(count)/fade
            result[channel, hit.start:hit.stop] += samples
    return result
