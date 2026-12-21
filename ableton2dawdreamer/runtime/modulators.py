"""Evaluate Live's six stock mapping devices on the Arrangement time line."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from . import macros, parameters, racks
from .automation import ModulationLane, sample_lane, send_db
from .midi import apply_midi, post_fx
from .routing import MidiRouting
from .zones import route, selector_gain


DIVISIONS = (1/16, 1/12, 1/8, 1/6, .25, 1/3, .5, 2/3, .75, 1, 1.25, 4/3, 1.5,
             2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128)
ENV_DIVISIONS = (1/12, 1/8, 1/6, .25, 1/3, .5, 2/3, 1, 4/3, 2, 4, 8, 12, 16, 24, 32)
CONTROLLERS = {1: "cc1", 2: "pitch_bend", 3: "channel_pressure",
               5: "cc11", 8: "cc74", 9: "cc64"}


@dataclass
class Signal:
    """Control levels on the common Max clock or a stepped oscillator's own grid."""
    values: np.ndarray | dict[int, np.ndarray]
    knots: np.ndarray | None = None
    center: float | np.ndarray | None = None

    def sample(self, route, beats, regular):
        values = self.values[route["slot"]] if isinstance(self.values, dict) else self.values
        if self.center is not None and "range" not in route and not route["unipolar"]:
            values = .5 + values - self.center
        grid = regular if self.knots is None else self.knots
        return values if beats is grid else np.interp(beats, grid, values)


def _power(value, low, high, exponent):
    return low + (high-low)*np.clip((value-low)/(high-low), 0, 1)**exponent


def _bend(x, amount):
    # Exponential segments with the straight line as their zero-curvature limit.
    k = amount * 3.91704
    return np.expm1(k*x)/np.expm1(k) if k else x


def _shape(phase, points):
    output = np.full_like(phase, points[0][1])
    for (a, low, _), (b, high, bend) in zip(points, points[1:]):
        segment = (phase >= a) & (phase < b)
        if segment.any():
            output[segment] = low + (high-low)*_bend((phase[segment]-a)/(b-a), bend)
    output[phase >= points[-1][0]] = points[-1][1]
    return output


def _restart(signal, frames, previous):
    # Shaper's 0.1 one-pole reaches a new curve gradually, even with Smooth off.
    return signal + (previous-signal)*.9**(frames+1)


def _slew(signal, seconds, rise, fall, linear=False):
    if not (rise or fall):
        return signal
    output = np.empty_like(signal)
    level = 0
    for i, (step, target) in enumerate(zip(np.diff(seconds, prepend=0), signal)):
        time = rise if target > level else fall
        if not time:
            level = target
        elif linear:
            level += np.clip(target-level, -step/time, step/time)
        else:
            level += (target-level)*(-np.expm1(-step/time))
        output[i] = level
    return output


def _lfo(c, phase, rng):
    shape = int(c["Shape"])
    if shape >= 5:
        # Stray bends a sine with a new random amplitude every half cycle.
        if shape == 7:
            phase = 2*phase
        cycles = np.arange(np.floor(phase.min()), np.floor(phase.max())+2)
        values = rng.random(len(cycles))
        if shape == 6:
            values = values.round()
        position = np.floor(phase)
        if shape in (7, 8):
            position += .5 - .5*np.cos(np.pi*(phase-position))
        signal = np.interp(position, cycles, values)
        if shape == 7:
            signal = .5 + .5*np.sin(3*(signal-.5)*np.sin(np.pi*phase))
    else:
        x = phase % 1
        skew = c["WaveShape"]/100
        if skew:
            power = 1/(1-.95*abs(skew))
            x = x**power if skew > 0 else 1-(1-x)**power
        if shape == 0:
            signal = .5 + .5*np.cos(2*np.pi*x)
        elif shape == 3:
            signal = 1 - abs(2*x-1)
        elif shape == 4:
            signal = (x >= .5).astype(float)
        else:
            signal = x if shape == 1 else 1-x
    if c["Steps"]:
        intervals = 25-c["Steps"]
        signal = np.round(signal*intervals)/intervals
    return signal


def _step_events(c, phase, seconds, clock, rate, levels):
    """Locate discontinuities between control ticks and ramp each over 1 ms."""
    changed = np.flatnonzero(np.diff(levels))
    width = int(rate*.001)
    if not changed.size:
        return None
    # Resolve crossings to one frame. At audio rates the entire period can
    # fit inside a control ramp, so keep the regular clock for dense changes.
    if changed.size * 2 > len(seconds):
        return None
    low, high = np.zeros_like(changed), np.full_like(changed, width)
    for _ in range(width.bit_length()):
        mid = (low+high)//2
        x = phase[changed] + (phase[changed+1]-phase[changed])*(mid/width)
        if c["Shape"] in (5, 6):
            # Random and Bin change only at a new cycle. Reuse the drawn levels.
            same = np.floor(x) == np.floor(phase[changed])
        else:
            same = _lfo(c, x, None) == levels[changed]
        low, high = np.where(same, mid, low), np.where(same, high, mid)
    frames = np.rint(seconds[changed]*rate) + high
    if np.any(np.diff(frames) <= width):
        return None
    times = np.r_[0, np.column_stack((frames, frames+width)).ravel()]/(rate*clock)
    return Signal(np.r_[levels[0], np.column_stack((levels[changed], levels[changed+1])).ravel()], times)


def _oscillator(source, seconds, clock, rate, rng):
    c = source["controls"]
    lfo = source["name"] == "LFO"
    if c["Time Mode"]:
        frequency = 1/(DIVISIONS[int(c["Sync Rate"])]*clock)
    elif lfo:
        frequency = _power(c["Freq Rate"], 0, 40, 8/3) * (10 if c["x10"] else 1)
    else:
        frequency = _power(c["Freq Rate"], .01, 10, 2.35614)
    if c["Jitter"]:
        frequency = frequency * (1 + c["Jitter"]/100*rng.uniform(-1, 1, len(seconds)))
    # A synced clock restarts on transport. A free clock starts at its saved phase.
    elapsed = np.maximum(0, seconds-512/rate) if c["Time Mode"] else seconds
    cycles = np.cumsum(np.diff(elapsed, prepend=0)*frequency)
    phase = cycles + c["Phase"]/100
    if lfo:
        if c["Hold"]:
            phase.fill(phase[0])
        signal = _lfo(c, phase, rng)
        stepped = c["Shape"] in (4, 5, 6) or (c["Steps"] and c["Shape"] < 4)
        if stepped and not c["Smooth"] and not source.get("automation"):
            if events := _step_events(c, phase, seconds, clock, rate, signal):
                return events
    else:
        if c["Time Mode"] and c["Shape"] == 0 and not c["Jitter"]:
            # Start each synced cycle on the next Max processing block.
            period = rate/frequency
            frames = np.rint(elapsed*rate)
            starts = 64*(1+np.floor((np.arange(frames[-1]//period+1)*period+1)/64))
            index = starts.searchsorted(frames, side="right")-1
            age = np.maximum(0, frames-starts[index.clip(min=0)])
            # Nine samples of group delay on a smooth segment of the curve.
            phase = np.maximum(0, age-9)/period + c["Phase"]/100
            if not np.any(c["Phase"]):
                signal = _shape(phase, source["curve"])
                previous = np.where(index > 0, source["curve"][-1][1], signal)
                return Signal(_restart(signal, age, previous))
        if c["Shape"] == 2:
            phase = np.full_like(seconds, c["Manual"]/100)
        elif c["Shape"] == 1:
            phase = np.minimum(1, phase)
        else:
            phase %= 1
        signal = _shape(phase, source["curve"])
    return Signal(signal)


def _envelope(c, time, gate, clock):
    scale = .001*_power(c["Global Time"], .01, 4, 2.1333)
    attack = scale*_power(c["Attack"], .1, 20000, 4)
    decay = scale*_power(c["Decay"], 1, 20000, 4)
    release = scale*_power(c["Release"], 1, 20000, 4)
    sustain = c["Sustain Mode"]*np.clip(1+c["Sustain"]/70, 0, 1)

    def level(t):
        if c["Loop Mode"] == 1:
            t = t % (ENV_DIVISIONS[int(c["Sync Rate"])]*clock)
        elif c["Loop Mode"] == 2:
            t = t % (attack+decay)
        up = _bend(np.clip(t/attack, 0, 1), -c["Attack Slope"]/100)
        down = _bend(np.clip((t-attack)/decay, 0, 1), -c["Decay Slope"]/100)
        return up - (1-sustain)*down

    out = level(np.minimum(time, gate))
    return out * (1 - _bend(np.clip((time-gate)/release, 0, 1), -c["Release Slope"]/100))


def _triggered(source, notes, seconds, clock, rate, rng):
    c = source["controls"]
    signal = np.zeros_like(seconds)
    envelope = source["name"] == "Envelope MIDI"
    if envelope:
        velocity_lane = np.zeros_like(seconds)
    else:
        period = DIVISIONS[int(c["Sync Rate"])]*clock if c["Time Mode"] else c["Freq Rate"]/1000
    starts = np.array([note[2]*clock for note in notes])
    boundaries = seconds.searchsorted(starts).tolist() + [len(seconds)]
    gate_end = 0
    for i, (_, velocity, _, duration, *_) in enumerate(notes):
        window = slice(boundaries[i], boundaries[i+1])
        t = seconds[window] - starts[i]
        if envelope:
            # Each attack retriggers the envelope. Only the last key up releases it.
            gate_end = max(gate_end, starts[i]+duration*clock)
            # Velocity sets the bipolar midpoint even when the level itself
            # is independent of velocity.
            velocity_lane[window] = velocity/127
            gain = velocity/127 if c["Velocity"] else 1
            signal[window] = gain*_envelope(c, t, gate_end-starts[i], clock)
        else:
            phase = np.maximum(0, t-9/rate)/period * (1+c["Jitter"]/100*rng.uniform(-1, 1))
            if c["Rand"]:
                phase += rng.random()
            y = _shape(phase % 1 if c["Loop"] else np.minimum(phase, 1), source["curve"])
            gain = 1+c["Velocity"]/100*(velocity/127-1)
            previous = signal[window.start-1] if window.start else 0
            signal[window] = _restart(y*gain, t*rate, previous)
    amount = c["Env.Feedback" if envelope else "Echoamount"]/100
    delay = c["Env Echo Time" if envelope else "Echotime"]/1000
    if delay and amount:
        indices = seconds.searchsorted(seconds-delay, side="right")-1
        for i, j in enumerate(indices):
            if 0 <= j < i:
                signal[i] += amount*signal[j]
    if envelope:
        depth = c["Amount"]/100
        return Signal(np.clip(signal*depth, 0, 1), center=.5*velocity_lane*depth)
    return Signal(signal)


def _expression(c, slot, notes, controllers, beats, clock, rng):
    def knob(key):
        return c[f"{key} {slot}"]

    source = int(knob("Source"))
    if source in CONTROLLERS:
        points = controllers.get(CONTROLLERS[source], [[0, 0]])
        x = sample_lane(points, beats)
        x[beats < points[0][0]] = 0
        if source == 2:
            x = .5*(1+x)
    else:
        x = np.zeros(len(beats))
        boundaries = beats.searchsorted([n[2] for n in notes]).tolist() + [len(beats)]
        for i, (pitch, velocity, *_) in enumerate(notes):
            if source == 0:
                value = velocity/127
            elif source == 4:
                value = pitch/127
            elif source == 6:
                value = .5 + rng.uniform(-.5, .5)*knob("Random Amount")/100
            else:
                count = int(knob("Increment Steps"))
                value = (i % count)/max(1, count-1)
            x[boundaries[i]:boundaries[i+1]] = value
    points = [(0, knob("Curve Min")/127, 0)]
    bend = knob("Curve A")
    if knob("Curve Type"):
        points.append((knob("Mid X")/127, knob("Mid Y")/127, bend))
        bend = knob("Curve B")
    points.append((1, knob("Curve Max")/127, bend))
    return _slew(_shape(x, points), beats*clock, knob("Smoothing Rise")/1000,
                 knob("Smoothing Fall")/1000, knob("Smoothing Type"))


def _follower(source, audio, times, rate, clock):
    c = source["controls"]
    if source["id"] not in audio:
        return Signal(np.zeros_like(times))  # An inactive rack chain.
    signal = audio[source["id"]].sum(axis=0, dtype=float)
    if tap := source.get("sidechain"):
        external = audio[tap["track"], tap["tap"]].sum(axis=0, dtype=float)
        # Live crossfades audio before detecting the stereo sum. Opposite
        # polarities can cancel both between channels and between inputs.
        mix = c["Mix"]
        if np.ndim(mix):
            mix = np.interp(np.arange(len(signal)), times*rate, mix)
        angle = mix*np.pi/200
        signal = np.cos(angle)*signal + np.sin(angle)*external
    power = .5*np.square(signal)
    integral = np.r_[0., np.cumsum(power)]
    delay = ((0, .125, .25, .5, 1, 2, 4)[int(c["Delay Synced"])]*clock if c["Delay Mode"] else c["Delay"]/1000)
    ends = np.maximum(0, np.rint((times-delay)*rate).astype(int) + 1)
    window = 1000
    energy = integral[np.minimum(ends, len(power))] - integral[np.clip(ends-window, 0, len(power))]
    gain = 10**(_power(c["Gain"], -70, 30, .515)/20)
    values = _slew(gain*np.sqrt(energy/window), times, c["Rise"]*.005, c["Fall"]*.005)
    values[0] = 0
    return Signal(np.clip(values, 0, 1), center=.25)


def _source_notes(track, notes, tempo, end, rate):
    """Route notes through only the MIDI effects preceding each device."""
    for source in track.get("modulators", ()):
        if source["name"] in ("Expression Control", "Shaper MIDI", "Envelope MIDI"):
            yield source["id"], apply_midi(notes, track["midi"][:source["index"]], tempo, end_beat=end,
                                          echo_end_beat=end, rate=rate, quantize_velocity=False)
    for i, device in enumerate(track.get("midi", ())):
        if device.get("type") == "midi_rack" and device.get("enabled", True):
            incoming = apply_midi(notes, track["midi"][:i], tempo, rate=rate, end_beat=end,
                                  echo_end_beat=end, keep_context=True)
            if switches := device.get("automation", {}).get("active"):
                incoming = [n for n in incoming if parameters.envelope_value(switches, n[2], stepped=True)]
            for chain in device["chains"]:
                yield from _source_notes(chain, route(device, chain, incoming), tempo, end, rate)
    patch = track.get("instrument", {})
    if "chains" in patch:
        selected = post_fx(track, notes, tempo, end, end, rate=rate)
        for chain in patch["chains"]:
            routed = route(patch, chain, selected) if selector_gain(patch, chain) else []
            yield from _source_notes(chain, routed, tempo, end, rate)


def _generate(source, notes, controllers, beats, times, clock, rate):
    name, c = source["name"], source["controls"]
    rng = np.random.default_rng(source.get("seed", 0))
    if name == "Expression Control":
        return Signal({slot: _expression(c, slot, notes, controllers, beats, clock, rng)
                       for slot in source["slots"]})
    if name in ("Envelope MIDI", "Shaper MIDI"):
        wave = _triggered(source, notes, times, clock, rate, rng)
        if name == "Envelope MIDI":
            return wave
    else:
        wave = _oscillator(source, times, clock, rate, rng)
    depth, offset = c["Depth"]/100, c["Offset"]/100
    signal = .5 + (wave.values-.5)*depth + .5*offset
    if c["Smooth"]:
        from scipy.signal import lfilter

        # Smooth is a 0–200 ms one-pole. Advance it one control interval
        # at a time, averaging the two ends of each input ramp.
        pole = 1 - 1/max(1, .002*c["Smooth"]*rate)
        feedback = pole**int(rate*.001)
        weight = (1-feedback)/2
        signal, _ = lfilter([weight, weight], [1, -feedback], signal,
                            zi=[.5*feedback + weight*signal[0]])
    return Signal(np.clip(signal, 0, 1), wave.knots)


SEND = parameters.fader_scale(send_db)


def _travel(tag, key, low):
    if tag == "TrackSendHolder" or (tag == "Operator" and key.startswith("opLevel")) or (tag, key) == ("DrumBuss", "trim"):
        return SEND
    if (tag, key) in (("Mixer", "level"), ("Operator", "opVolume")):
        return parameters.FADER
    if tag == "UltraAnalog" and (scale := parameters.ANALOG_SCALES.get(key.rstrip("1234"))):
        return lambda v: parameters._inverse(scale[0], v), scale[0]
    if tag == "Drift" and key in ("level", "level2", "noiseLevel"):
        return parameters.drift_travel, parameters.drift_gain
    if scale := parameters.MAPPED_KNOBS.get((tag, key)):
        return scale
    if low > 0 and parameters.logarithmic(tag, key):
        return np.log, np.exp
    return None, None


def _clip_lane(clips, neutral):
    """Clip modulation returns to the underlying setting between clips."""
    for clip in clips:
        start, end = clip["start"], clip["end"]
        if start > 0:
            yield [start, neutral]
        yield from parameters.clip_points((start, end), clip, clip["points"])
        yield [end, neutral]


def _map_clock(regular, sources, lane, clip):
    # Stepped LFOs carry their own clocks. Sample the regular grid only for
    # continuous signals, automation, or clip modulation.
    clocks = [s.knots for s in sources if s.knots is not None]
    if not clocks or len(clocks) < len(sources) or len(lane) > 1 or clip:
        clocks.append(regular)
    if not clip:
        ticks = clocks[0] if len(clocks) == 1 else np.unique(np.concatenate(clocks))
        return ticks, ticks

    # Sample both limits of a step, writing both values at its exact beat.
    times = [np.array([p[0] for p in points]) for points in (lane, clip)]
    jumps = np.unique(np.concatenate([t[1:][np.diff(t) == 0] for t in times]))
    jumps = jumps[jumps > 0]
    ticks = np.unique(np.concatenate([*clocks, *times]))
    ticks = ticks[ticks >= 0]
    indices = ticks.searchsorted(jumps)
    return np.insert(ticks, indices, np.nextafter(jumps, -np.inf)), np.insert(ticks, indices, jumps)


def _map(key, link, lane, signals, regular):
    routes = link["routes"]
    sources = [signals[route["source"]] for route in routes]
    tag = link["device"]
    # Fader envelopes have +1 at unity. Bipolar controls rest at zero.
    level = ((key == "level" and tag in ("Mixer", "MixerDevice", "TrackSendHolder", "StereoGain", "UltraAnalog"))
             or key == "opVolume" or key.startswith("opLevel"))
    clip = list(_clip_lane(link.get("clips", ()), float(level)))
    beats, grid = _map_clock(regular, sources, lane, clip)
    low, high = link["bounds"]
    forward, inverse = _travel(tag, key, low)
    a, b = low, high
    if forward:
        a, b = forward(low), forward(high)
        lane = [[t, forward(v), *curve] for t, v, *curve in lane]
    base = sample_lane(lane, beats, discrete=link["discrete"])
    position = (base-a)/(b-a)
    if clip:
        amount = sample_lane(clip, beats)
        if level:
            position *= (amount + 1) / 2
        elif key in ("pan", "balance", "opPan", "simplerPan", "drumPan", "volume_db"):
            position += amount * np.minimum(position, 1 - position)
        elif key in ("opTranspose", "semitones"):
            position = (np.trunc(base + amount)-a)/(b-a)
        elif (tag, key) == ("Drift", "transpose"):
            position = np.rint((position + amount/2)*(b-a))/(b-a)
        else:
            position += amount / 2
    for route, source in zip(routes, sources):
        signal = source.sample(route, beats, regular)
        if "range" in route:
            start, end = route["range"]
            position = start + (end-start)*signal
        else:
            position += route["amount"]*(signal if route["unipolar"] else 2*signal-1)
    position = np.clip(position, 0, 1)
    values = a + (b-a)*position
    if inverse:
        values = np.array([inverse(x) for x in values])
        values = np.where(position == 0, low, np.where(position == 1, high, values))
    values = np.clip(values, low, high)
    if link["discrete"]:
        values = np.floor(values+.5)
    # Keep both ends of each plateau. Switches and held MIDI values can span many bars.
    changes = np.diff(values) != 0
    keep = np.r_[True, changes] | np.r_[changes, False]
    points = np.column_stack((grid[keep], values[keep])).tolist()
    return ModulationLane(points) if routes else points


def _targets(strip):
    for key, link in strip.get("send_modulation", {}).items():
        yield "level", link, strip["send_automation"], key
    for device in [strip, *strip.get("midi", ()), strip.get("instrument", {}), *strip["effects"]]:
        for key, link in device.get("modulation", {}).items():
            if key.startswith("MacroControls."):
                lanes, label = device["macros"][str(1+int(key.split(".")[1]))], "automation"
            elif key == "selector" and "chains" in device:
                lanes, label = device, "selector_lane"
            else:
                lanes, label = device["automation"], key
            yield key, link, lanes, label


def _analysis_passes(tracks, followers):
    """Each dependent detector needs to hear the preceding modulation."""
    def inputs(strip, end):
        devices = [*strip.get("midi", ()), strip.get("instrument", {}), *strip["effects"][:end]]
        if end is None:
            devices.append(strip)
        return {r["source"] for dev in devices for link in dev.get("modulation", {}).values()
                for r in link["routes"] if r["source"] in followers}

    strips = {s["id"]: s for s in racks.strips(*tracks)}
    dependencies = {}
    for strip in strips.values():
        for source in strip.get("modulators", ()):
            if source["id"] not in followers:
                continue
            upstream = inputs(strip, source["index"])
            if route := source.get("sidechain"):
                external = strips[route["track"]]
                end = {"PreFxOut": 0, "PostFxOut": len(external["effects"]), "PostMixerOut": None}
                upstream.update(inputs(external, end[route["tap"]]))
            dependencies[source["id"]] = upstream

    passes = 0
    while dependencies:
        ready = [key for key, upstream in dependencies.items() if upstream.isdisjoint(dependencies)]
        if not ready:
            # A feedback loop may never converge. Bound the offline approximation.
            return passes + 4
        for key in ready:
            del dependencies[key]
        passes += 1
    return passes


def prepare(song, rate, frames, capture):
    """Resolve control sources before rack macros and the ordinary automation pass."""
    tracks = [*song["tracks"], *song["returns"], song["main"]]
    if not any(strip.get("modulators") or any(_targets(strip)) for strip in racks.strips(*tracks)):
        return song
    song = deepcopy(song)
    tracks = [*song["tracks"], *song["returns"], song["main"]]
    tempo, end = song["tempo"], song["end"]
    clock = 60/tempo
    # Max control messages are interpolated on the host's 1 ms grid.
    tick = int(rate*.001)
    beats = np.arange(0, frames+tick, tick)/(rate*clock)
    times = np.maximum(0, beats*clock - tick/rate)
    midi = MidiRouting(song["tracks"], tempo, end, rate, end, solo=song.get("solo", ()))
    signals, followers = {}, {}
    for track in tracks:
        sources = [source for strip in racks.strips(track) for source in strip.get("modulators", ())]
        if not sources:
            continue
        incoming, controllers = midi.inputs.get(track["id"], ([], {}))
        notes = dict(_source_notes(track, incoming, tempo, end, rate))
        for source in sources:
            key = source["id"]
            for label, points in source.get("automation", {}).items():
                source["controls"][label] = sample_lane(points, beats)
            if source["name"] == "Envelope Follower":
                followers[key] = source
            else:
                signals[key] = _generate(source, notes.get(key), controllers, beats, times, clock, rate)
    pending = []
    for strip in racks.strips(*tracks):
        for key, link, lanes, label in _targets(strip):
            if any(r["source"] in followers for r in link["routes"]):
                # Always add modulation to the original automation, even on feedback passes.
                pending.append((key, link, lanes, label, lanes[label]))
            else:
                lanes[label] = _map(key, link, lanes[label], signals, beats)
    for _ in range(_analysis_passes(tracks, followers)):
        audio = capture(song)
        for key, source in followers.items():
            signals[key] = _follower(source, audio, times, rate, clock)
        del audio
        for key, link, lanes, label, original in pending:
            lanes[label] = _map(key, link, original, signals, beats)
    return song
