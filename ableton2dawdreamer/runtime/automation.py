"""Interpolate saved parameter envelopes onto Faust control lanes."""

from itertools import pairwise, repeat
import math

import numpy as np

from . import TIME_TICKS, parameters, performance
from .parameters import ModulationLane
from .zones import selector_levels


LATENCY_ALIGNED_AUTOMATION = parameters.EXTERNAL_BYPASS | {
    "amp", "cabinet", "drum_buss", "dynamic_tube", "dynamic_tube_hq", "erosion",
    "echo", "grain_delay", "mixer", "multiband", "multiband_sc", "send",
    "glue", "glue_sc", "glue_os", "glue_sc_os", "pedal", "pedal_hq", "resonators",
}
MIXER_ENVELOPE_FLOOR_DB = -69.9999
CONTROL_INTERVAL = 200


def reads_ahead(kind, key):
    # Sync taps and Redux acquisition read the next frame's control value.
    return (kind == "delay" and key.startswith("sync_")) or (kind, key) == ("redux", "hz")


def control_strides(kind, key, frames, values, travel=None):
    """Sample moving knobs every 0.1% of travel, at least 200 frames apart."""
    if (kind, key) == ("erosion", "frequency_hz"):
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("invalid Erosion frequency sweep")
        travel = np.log(values) / math.log(18000 / 20)
    elif ((kind == "delay" and key.startswith("sync_offset")) or (kind == "redux" and key == "bits")
          or (kind in ("gate", "gate_sidechain") and key == "threshold")):
        return repeat(CONTROL_INTERVAL, len(frames))
    if travel is not None:
        return (max(CONTROL_INTERVAL, round(span/max(1, 1000*abs(delta))))
                for span, delta in zip(np.diff(np.ceil(frames)), np.diff(travel)))


def effect_automation_block(effects, tempo, rate, mixers=()):
    # DawDreamer updates Faust parameters at host block boundaries.
    block = 128
    for mixer in mixers:
        lanes = mixer.get("automation", {})
        if "level" in lanes or lanes.keys() & PAN_OUTPUTS.keys() or mixer.get("send_automation"):
            return 1  # Preserve the short mixer ramps.
        if lanes:
            block = 16
    frames_per_beat = 60 * rate / tempo
    for effect in effects:
        kind = effect["kind"]
        if not (lanes := effect.get("automation")):
            continue
        if kind == "utility" and lanes.keys() & {"level", "balance"}:
            return 1
        block = min(block, 16)
        if kind not in LATENCY_ALIGNED_AUTOMATION:
            continue
        for key, points in lanes.items():
            if reads_ahead(kind, key):
                return 1
            if kind == "grain_delay" and key != "clock_reset":
                frames = control_frames(np.array([p[0] for p in points]), rate, tempo)
                # A ramp can finish one frame before a switch at the same tick.
                if (frames % 1).any():
                    return 1
                block = math.gcd(block, CONTROL_INTERVAL, *frames.astype(int))
                continue
            quantize = round if key == "clock_reset" else math.ceil
            frames = [quantize(p[0] * frames_per_beat) for p in points if math.isfinite(p[0])]
            strides = control_strides(kind, key, frames, [p[1] for p in points])
            block = math.gcd(block, *frames, *(strides or ()))
            if block == 1:
                return 1
    return block


def control_values(controls, lanes, key, default=0):
    yield controls.get(key, default)
    yield from (point[1] for point in (lanes or {}).get(key, ()))


def mixer_has_gain(level, points):
    if not points:
        return level > 0
    floor = 10 ** (MIXER_ENVELOPE_FLOOR_DB / 20)
    return any(point[1] > floor for point in points)


def smooth_lane(curve, width):
    # Two centered averages reproduce the quadratic approach to a step.
    for _ in range(2):
        padded = np.pad(curve, ((width - 1)//2, width//2), mode="edge")
        summed = np.cumsum(np.insert(padded, 0, 0.), dtype=np.float64)
        curve = (summed[width:] - summed[:-width]) / width
    return curve


def send_db(travel):
    db = 40 * (travel - 1) - 200 * np.maximum(0, .405 - travel) ** 2
    return np.maximum(db, -70 + 1e-5 * travel)


def crossfade_taper(curve):
    """Live interpolates the two opposing gains on a 1/64 travel grid."""
    position = np.linspace(-1, 1, 129)
    if curve == 6:
        db = [parameters.mixer_db(1-max(x, 0)) for x in position]
        gain = 10**(np.array(db)/20)
    else:
        # Equal power, unity through center, or a narrow cut near the end.
        if curve == 5:
            travel = (position-.9)/.06
        else:
            travel, knee = ((position-.47)/.47, .5) if curve == 4 else (position/.95, .55)
            t = np.clip((travel-knee)/(1-knee), 0, 1)
            travel += (1-travel)*t*t*(3-2*t)
        if curve < 3:
            travel = (travel+1)/2
        angle = np.pi/2 * np.clip(travel, 0, 1)
        gain = np.cos(angle)
        if curve < 2:
            # Attenuate the common center of the equal-power pair.
            gain -= (2**-.5 - .5, .125)[curve] * np.sin(2*angle)
    gain[gain < .00031623] = 0
    gain[-1] = 0
    return lambda x: np.array([np.interp(side, position, gain) for side in (x, -x)])


def crossfader(song, rate):
    """Share the two crossfader gains across tracks, groups and returns."""
    points = song["main"].get("crossfade", [[0, 0]])
    taper = crossfade_taper(song["crossfade_curve"])
    if len(points) == 1:
        a, b = taper(np.array([points[0][1]]))
    else:
        beats, values = np.array([p[:2] for p in points]).T
        frames = beats * (60 * rate / song["tempo"])
        a, b = mixer_curve(taper, frames, values, points, rate, song["tempo"])

    def gain(assignment):
        if len(assignment) == 1:
            return (a, np.ones(1), b)[int(assignment[0][1])]
        width = round(rate * .002)
        events, values = control_updates(assignment, rate, song["tempo"], stepped=True)
        result = np.ones(max(a.size, events[-1]+width+1), dtype=np.float32)
        for state, side in ((0, a), (2, b)):
            active = (values == state).astype(float)
            weight = controller_curve((events, active), width, initial=active[0], immediate=True)
            result += np.pad(weight, (0, result.size-weight.size), mode="edge") * (
                np.pad(side, (0, result.size-side.size), mode="edge") - 1)
        return result
    return gain


def fader_travel(values, send):
    """Interpolate in Live fader travel, including the extended low-gain region."""
    # The input floor to unity ramp in Mixer Fader and Send defines this scale.
    slope, knee = (40, .405) if send else (34, .477)
    top = 1 + 20 * math.log10(max(1, values.max())) / slope
    travel = np.append(np.linspace(0, knee, 65), top)
    db = send_db(travel) if send else np.array([parameters.mixer_db(x) for x in travel])
    db[0] = -70
    point_db = 20 * np.log10(np.maximum(.0003162277571, values))
    point_travel = np.where(point_db <= MIXER_ENVELOPE_FLOOR_DB, 0, np.interp(point_db, db, travel))

    def taper(position):
        gain = 10 ** (np.interp(position, travel, db) / 20)
        return np.where(position <= 0, 0, gain)

    return point_travel, taper


def mixer_level_curve(frames, values, positions, send, smooth_rate=None, chain=False):
    travel, taper = fader_travel(values, send)
    position = np.interp(positions, frames, travel)
    if smooth_rate:
        if chain:
            position = np.pad(position, (0, round(.002*smooth_rate)), mode="edge")
        position = smooth_lane(position, round((.002 if chain else .004)*smooth_rate))
    return taper(position)


def valid_times(beats):
    return beats[0] >= 0 and np.isfinite(beats).all() and np.all(beats[1:] >= beats[:-1])


def envelope_positions(frames, points, updates=None):
    positions = (np.arange(math.ceil(frames[-1]) + 1, dtype=np.float64) if updates is None
                 else updates.astype(np.float64))
    basis = None
    for left, right, knot in zip(frames, frames[1:], points):
        if len(knot) == 2 or left == right:
            continue
        handles = knot[2]
        if len(handles) != 4 or not all(0 <= v <= 1 for v in handles):
            raise ValueError("invalid cubic automation handles")
        x1, y1, x2, y2 = handles
        # Both axes of the cubic are relative to its endpoints. Invert
        # the time axis before mapping progress through the parameter taper.
        if basis is None:
            t = np.linspace(0, 1, 4097)
            basis = 3 * (1-t)**2 * t, 3 * (1-t) * t**2, t**3
        c1, c2, end = basis
        bounds = (math.ceil(left), math.ceil(right)) if updates is None else updates.searchsorted([left, right])
        window = slice(*bounds)
        span = right - left
        progress = (positions[window] - left) / span
        y = np.interp(progress, end + x1*c1 + x2*c2, end + y1*c1 + y2*c2)
        positions[window] = left + span*y
    return positions


def split_loops(positions):
    return np.split(positions, np.flatnonzero(np.diff(positions) < 0) + 1)


def sample_lane(points, positions, frames_per_beat=1, *, discrete=False, log=False, stride=None):
    """Read an envelope at beat or frame positions, including loop wraps."""
    times = np.array([p[0] for p in points]) * frames_per_beat
    values = np.array([p[1] for p in points])
    if discrete:
        return values[np.maximum(0, times.searchsorted(positions, side="right")-1)]
    return _sample_curve(points, times, values, positions, log=log, stride=stride)


def _sample_curve(points, times, values, positions, *, log, stride):
    if stride:
        # Each ramp restarts its control clock at the first frame of its knot.
        knots = np.ceil(np.round(times, 8))
        index = np.maximum(0, knots.searchsorted(positions, side="right") - 1)
        positions = times[index] + np.floor((positions - knots[index]) / stride) * stride
    if any(len(p) > 2 for p in points):
        # Curve inversion needs increasing positions within each pass.
        runs = split_loops(np.atleast_1d(positions))
        warped = np.concatenate([envelope_positions(times, points, run) for run in runs])
        positions = warped if np.ndim(positions) else warped[0]
    if log:
        return np.exp(np.interp(positions, times, np.log(values)))
    return np.interp(positions, times, values)


PAN_OUTPUTS = {"pan": ("ll", "rr"), "left": ("ll", "lr"), "right": ("rl", "rr")}


def pan_gains(key, position):
    """Stereo balance is unity at center. Split pan places each input independently."""
    scale = math.sqrt(2) if key == "pan" else 1
    angle = (np.clip(position, -1, 1) + 1) * (np.pi / 4)
    return np.array([np.where(angle == np.pi/2, 0, np.cos(angle)), np.sin(angle)]) * scale


def mixer_controls(pan, level=1, split=None):
    matrix = {"level": level}
    positions = (("pan", pan),) if split is None else zip(("left", "right"), split, strict=True)
    for key, value in positions:
        if not -1 <= value <= 1:
            raise ValueError(f"{key}={value} outside [-1, 1]")
        matrix.update(zip(PAN_OUTPUTS[key], pan_gains(key, value)))
    return matrix


def mixer_curve(taper, frames, values, points, rate, tempo):
    """Interpolate channel gains between mixer control updates, including 4 ms rounded corners."""
    times, first, counts = np.unique(frames, return_index=True, return_counts=True)
    incoming, outgoing = values[first], values[first + counts - 1]
    slopes = np.r_[0, (incoming[1:] - outgoing[:-1]) / np.diff(times), 0]
    half = .002 * rate
    ticks = np.arange(0, math.ceil(2*half) + 8, 8)
    span = ticks[-1]
    # Snap the beginning of the transition in beats before locating its sample.
    per_beat = 60 * rate / tempo
    beats = np.rint((times - half) / per_beat * TIME_TICKS) / TIME_TICKS
    starts = np.maximum(0, np.floor(beats * per_beat).astype(int))
    # A fast move splits into two ramps. The following segment runs 48
    # samples behind the normal clock at either project rate.
    split = (incoming != outgoing) | (abs(slopes[:-1]) * half > .01)
    offsets = times - half - starts - 48 * split
    if times[0] == 0:
        offsets[0] = span - 2*half + 1
    gaps = np.diff(starts, prepend=-span, append=starts[-1]+span)
    isolated = np.minimum(gaps[:-1], gaps[1:]) >= span
    offsets[~isolated] = 0

    # Sample only the control updates on straight ramps. Curved envelopes
    # still go through the shared cubic time mapping.
    curved = any(len(point) > 2 for point in points)
    if curved:
        values = np.interp(envelope_positions(frames, points), frames, values)
        frames = np.arange(len(values))

    def sample(t):
        return np.interp(t, frames, values)

    length = math.ceil(times[-1]) + span + 1
    if not isolated.any():
        # Modulators can write an uninterrupted stream of sub-4 ms updates.
        return taper(sample(np.arange(length))).astype(np.float32)

    def quadratic(a, b, c, x):
        return (1-x)**2*a + 2*x*(1-x)*b + x**2*c

    x = np.minimum(ticks / (2*half), 1)
    initial = taper(values[0])
    gains = np.empty((len(initial), length), dtype=np.float32)
    gains[:, :starts[0]] = initial[:, None]

    def draw(start, stop, updates, levels):
        window = np.arange(start, stop)
        for channel, lane in zip(gains, levels):
            channel[start:stop] = np.interp(window, updates, lane)

    for j, (start, stop) in enumerate(pairwise(np.append(starts, length-1))):
        if not isolated[j]:
            # Closely spaced events leave no room for a full transition.
            gains[:, start:stop+1] = taper(sample(np.arange(start, stop+1)))
            continue
        before, after = slopes[j:j+2]
        left = sample(start + (offsets[j-1] if j else 0))
        right = sample(start + 2*half + offsets[j])
        updates = ticks
        if times[j] == 0:
            # Playback starts with the first gain update already applied.
            updates = np.maximum(0, ticks - 1)
            knots = left + (sample(2*half)-left)*x*(1+x)/2
            knots[0] = knots[1]
        elif split[j]:
            target = outgoing[j]
            mid = (left + target)/2
            a = left + before*half/4
            b = (target + right - after*half/2)/2
            knots = np.where(x < .5, quadratic(left, a, mid, 2*x),
                             quadratic(mid, b, right, 2*x-1))
        else:
            handle = (left + before*half + incoming[j])/2
            knots = quadratic(left, handle, right, x)

        end = start + updates[-1]
        knots[-1] = sample(end + offsets[j])
        corners = taper(knots)
        if j:
            corners[:, 0] = gains[:, start]
        draw(start, end, start + updates, corners)

        # Straight ramps update every 1/64 of travel, at least 256
        # frames apart. The next corner can interrupt the final interval.
        if not after:
            gains[:, end:stop+1] = corners[:, -1, None]
        elif curved or not isolated[j+1]:
            gains[:, end:stop+1] = taper(sample(np.arange(end, stop+1) + offsets[j]))
        else:
            stride = max(256, int(min(length, 1 / (64 * abs(after)))))
            steps = np.arange(end, stop+1, stride)
            last = min(steps[-1] + stride, times[j+1] - offsets[j])
            steps = np.append(steps, last)
            draw(end, stop+1, steps, taper(knots[-1] + after*(steps-end)))
    return gains


def filter_delay_time_curve(frames, values, positions, rate, *, sync_offset=False):
    curve = None if sync_offset else np.rint(np.interp(positions, frames, values))
    for left, right, first, last in zip(frames, frames[1:], values, values[1:]):
        if right-left <= .025*rate or first == last:
            continue
        segment = slice(math.ceil(left), math.ceil(right))
        if sync_offset:
            positions[segment] = np.maximum(left, positions[segment] - .0025*rate)
        else:
            # A free-time ramp advances in whole milliseconds from its starting value.
            progress = np.clip((positions[segment]-left)/(right-left), 0, 1)
            curve[segment] = np.rint(first) + np.trunc((last-first)*progress)
    return np.interp(positions, frames, values) if sync_offset else curve


# Specialization removes disabled voices, unused modulation and MIDI-overridden tuning.
PRUNABLE_CONTROLS = {
    "operator_fm": set(parameters.OPERATOR_KNOBS.values()) | {"opLfoRate"},
    "tension": set(parameters.TENSION_KNOBS.values()),
    "collision": {"malletVolume", "malletStiffness", "noiseVolume", "volume1", "volume2", "level"},
    "corpus": {"frequency"},
    **dict.fromkeys(("eq8", "eq8_os"), {"scale"} | {
        f"{bank}{parameter}{index}" for bank in ("", "b") for index in range(1, 9)
        for parameter in ("hz", "q", "db", "mode")
    }),
}


def operator_updates(key, points, rate, tempo):
    """Ratio knobs hold each setting for at least one control interval."""
    if not key.startswith(("opCoarse", "opFine", "opFeedback")):
        return None
    knots = np.ceil([p[0] * (60 * rate / tempo) for p in points]).astype(np.int64)
    values = np.array([p[1] for p in points])
    if key.startswith("opFine"):
        strides = (max(CONTROL_INTERVAL, int(span / max(1, abs(delta))))
                   for span, delta in zip(np.diff(knots), np.diff(values)))
    else:
        strides = repeat(max(1, int(.0312*rate)) if key.startswith("opCoarse") else CONTROL_INTERVAL)
    return _update_grid(knots, values, strides)


def _update_grid(frames, values, strides):
    """Keep the knots and sample each moving segment on its own clock."""
    ticks = [np.arange(left + step, right, step) for left, right, a, b, step
             in zip(frames, frames[1:], values, values[1:], strides) if a != b and right-left > step]
    return np.unique(np.concatenate(([0], frames, *ticks)))


def controller_curve(events, slew_frames=0, *, initial=0., immediate=False, length=None):
    frames, levels = events
    if not slew_frames:
        durations = np.diff(frames, append=length if length is not None else frames[-1]+1)
        durations[0] += frames[0]
        return np.repeat(levels, durations)
    return _ramp_curve(frames, frames + slew_frames, levels, initial, immediate)


def _ramp_curve(starts, ends, levels, initial=None, immediate=False):
    """Draw linear gain changes, holding the last value between ramps."""
    current = levels[0] if initial is None else initial
    curve = np.full(ends.max()+1, current, dtype=np.float32)
    durations = np.diff(starts, append=len(curve))
    for start, end, duration, target in zip(starts, ends, durations, levels):
        width = int(end-start)
        count = min(duration, width)
        if count:
            elapsed = np.arange(count) + int(immediate)
            curve[start:start+count] = current + (target-current)*(elapsed/width)
        curve[start+count:start+duration] = target
        # An interruption starts the next ramp at the gain reached so far.
        current = current + (target-current)*(count/width) if width else target
    return curve


def chain_slew(curve, frames, rate, *, level=False):
    """Apply chain mixer targets over the following millisecond ramp."""
    jumps = frames[1:][np.diff(frames) == 0]
    step = round(.001*rate)
    delayed = np.pad(curve, (step+3, 0), mode="edge")
    for frame in np.unique(jumps):
        start = math.floor(frame - .002*rate)
        if start < 2:
            continue
        ticks = start + step*np.arange(5)
        if level:
            # The two centered averages straddle the first sample of the step.
            samples = math.ceil(frame) + step*np.arange(-2, 3)
            values = .5*(curve[samples-1]+curve[samples-2])
        else:
            values = curve[ticks]
        stop = ticks[-1] + step + 3
        delayed[start:stop] = np.interp(np.arange(start, stop), ticks + step + 3, values)
    return delayed


def _utility_pan(automation, frames_per_beat):
    """Ramp the combined left and right gains between modulation updates."""
    beats, balance = np.asarray(automation["balance"]).T
    level = automation.get("level")
    gain, label = 1, "pan_gain"
    if isinstance(level, ModulationLane):
        times, values = np.asarray(level).T
        grid = np.union1d(beats, times)
        balance = np.interp(grid, beats, balance)
        gain = np.interp(grid, times, values)
        beats, label = grid, "level"
    frames = beats*frames_per_beat
    positions = np.arange(math.ceil(frames[-1])+1)
    angle = (balance+1)*(np.pi/4)
    left = np.interp(positions, frames, gain*np.cos(angle))
    right = np.interp(positions, frames, gain*np.sin(angle))
    return {label: np.hypot(left, right), "balance": np.arctan2(right, left)*(4/np.pi)-1}


BLOCK = 512
MASTER_LEVEL = {"analog": "level", "electric": "volume", "tension": "bodyLevel", "collision": "level"}


def block_start(frame):
    return frame - frame % BLOCK


def control_frames(beats, rate, tempo, *, roundoff=True):
    """Snap to Live's beat grid before converting to fractional sample positions."""
    frames = np.rint(beats * TIME_TICKS) * (60 * rate / (TIME_TICKS * tempo))
    return np.round(frames, 8) if roundoff else frames


def note_frame(beat, rate, tempo):
    return math.ceil(control_frames(beat, rate, tempo))


def master_blocks(kind, points, rate, tempo):
    """Last target per block and the processing intervals triggered by gain changes."""
    frames, values = control_updates(points, rate, tempo)
    blocks = block_start(frames)
    last = np.r_[np.diff(blocks) != 0, True]
    changes = blocks[1:][np.diff(values) != 0]
    # A change at the coast deadline starts a new run, even if the two touch.
    coast = {"analog": 2 if rate == 44100 else 3, "electric": round(3.04*rate/BLOCK)}.get(kind, 0)
    duration = (1 + coast)*BLOCK
    gaps = np.diff(changes) >= duration
    starts = np.r_[changes[:1], changes[1:][gaps]]
    ends = np.r_[changes[:-1][gaps], changes[-1:]] + duration
    return blocks[last], values[last], np.column_stack((starts, ends))


def master_runs(device, rate, tempo):
    kind = device["kind"]
    lane = device.get("automation", {}).get(MASTER_LEVEL.get(kind))
    return master_blocks(kind, lane, rate, tempo)[2] if lane else ()


def active_clock(runs):
    """Accumulate time inside each run and hold constant across gaps."""
    if not len(runs):
        return lambda frame: 0
    edges = runs.ravel().astype(float)
    elapsed = np.cumsum(runs[:, 1] - runs[:, 0], dtype=float)
    ticks = np.repeat(np.r_[0, elapsed], 2)[1:-1]
    return lambda frame: np.interp(frame, edges, ticks)


def physical_master(kind, points, rate, tempo, first_note):
    """Live applies the last gain target in each render block on a millisecond tick."""
    def dial(level):
        x = np.sqrt(level)
        return np.maximum(127*x/128, (127*x-1)/126)

    if kind == "analog":
        # Analog stores squared gain in the patch. Recover knob travel for ramps.
        points = [(t, dial(v), *curve) for t, v, *curve in points]
    block, values, runs = master_blocks(kind, points, rate, tempo)
    clock = active_clock(runs)
    first = block_start(note_frame(first_note, rate, tempo))
    awake = int(clock(first))
    origin = -32 if kind == "tension" else first - awake + 16
    tick = round(.001*rate)
    if kind == "analog" and awake:
        # Pack up to 400 ms of active smoothing immediately before the attack.
        lead = min(awake, BLOCK*round(.4*rate/BLOCK))
        before = block < first
        block[before] = first - lead + np.minimum(lead, clock(block[before]))
    starts = block + (origin-block) % tick
    if kind == "collision":
        return controller_curve((starts+tick, values))
    if kind != "electric":
        values = np.array([parameters.knob(v) for v in values])
    # A fresh target interrupts the 4000-sample linear amplitude ramp.
    gains = _ramp_curve(starts, starts + 4000, values**2, immediate=kind != "tension")
    if kind == "analog":
        return gains
    return dial(gains) if kind == "tension" else np.sqrt(gains)


def instrument_automation(kind, lanes, tempo, rate, factor):
    """Align Faust blocks to MIDI events and knob updates before oversampling."""
    grid = 0
    prepared = lanes.copy()
    for key, points in lanes.items():
        if key in performance.ROUTES:
            frames, values = performance.midi_controller_events(points, rate, tempo, pitch_bend=key == "midiBend")
            slew = round(.020 * rate) if (kind, key) == ("drift", "midiPressure") else 0
            grid = 1 if slew else math.gcd(grid, *frames)
            prepared[key] = controller_curve((frames * factor, values), slew * factor)
        elif (kind, key) in parameters.SAMPLED_KNOBS:
            grid = 1  # Latch the knob on the exact note frame.
        else:
            grid = math.gcd(grid, 16)
            if key == "opTranspose":
                # A held note accumulates phase error if a pitch step lands a block late.
                grid = math.gcd(grid, *(math.ceil(p[0]*rate*60/tempo) for p in points))
            updates = operator_updates(key, points, rate, tempo)
            if updates is not None:
                grid = math.gcd(grid, *updates)
    return performance.controller_block(grid), prepared


def automate(processor, name, kind, params, automation, *, tempo, rate, sample_rate,
             first_note=0., frame_offset=0, output_offset=0, specialized=()):
    if not automation:
        return
    operator = kind == "operator_fm"
    mixer = kind in ("mixer", "send")
    chain = kind == "chain_mixer"
    filter_delay = kind.startswith("filter_delay")
    family = kind.removesuffix("_sidechain").removesuffix("_hq").removesuffix("_multi")
    if family == "sample_gate":
        family = "simpler"

    def bind(label, curve, delay=0):
        if mixer:
            delay += frame_offset
        if delay:
            curve = np.pad(curve, (delay, 0), mode="edge")
        if not processor.set_automation(params[label]["name"], curve.astype(np.float32, copy=False)):
            raise ValueError(f"{name}: failed to automate {label}")

    if kind == "utility" and isinstance(automation.get("balance"), ModulationLane):
        automation = automation | _utility_pan(automation, 60*sample_rate/tempo)
    for key, points in automation.items():
        param = params.get(key)
        pan = (chain or kind == "mixer") and key in PAN_OUTPUTS
        # MIDI, clocks and combined gains already have one sample per frame.
        sampled = isinstance(points, np.ndarray) and points.ndim == 1
        if param is None and not pan:
            if (sampled and key in performance.ROUTES) or key in specialized or key in PRUNABLE_CONTROLS.get(kind, ()):
                continue
            raise ValueError(f"{name}: unknown {kind} automation control {key}")
        if sampled:
            bind(key, points)
            continue
        beats, values = np.asarray([p[:2] for p in points], dtype=np.float64).T
        low, high = (-1, 1) if pan else (param["min"], param["max"])
        if np.isclose(values.min(), low, rtol=1e-6, atol=0):
            values = np.maximum(low, values)
        if np.isclose(values.max(), high, rtol=1e-6, atol=0):
            values = np.minimum(high, values)
        if (not valid_times(beats) or not np.isfinite(values).all()
                or values.min() < low or values.max() > high):
            raise ValueError(f"{name}: invalid automation for {key}")
        if MASTER_LEVEL.get(kind) == key:
            bind(key, physical_master(kind, points, sample_rate, tempo, first_note))
            continue
        if kind == "grain_delay" and key != "clock_reset":
            events = control_updates(points, sample_rate, tempo, stepped=param["step"] == 1,
                                     log=parameters.logarithmic(kind, key))
            bind(key, controller_curve(events), delay=frame_offset)
            continue
        updates = operator_updates(key, points, rate, tempo) if operator else None
        if (kind, key) == ("redux", "hz"):
            # Redux retains fractional phase down to the last bit.
            frames = control_frames(beats, sample_rate, tempo, roundoff=False)
        else:
            frames = beats * (60 * (rate if updates is not None else sample_rate) / tempo)
        if not mixer:
            frames += frame_offset
        if key == "clock_reset":
            frames = np.rint(frames)
        elif output_offset and key != "active" and (kind, key) != ("erosion", "frequency_hz"):
            frames += output_offset
        scale = parameters.SAMPLED_KNOBS.get((kind, key))
        travel = [scale[0](v) for v in values] if scale else None
        if updates is not None:
            frames = np.ceil(frames).astype(np.int64) * (sample_rate // rate)
            updates *= sample_rate // rate
        elif strides := control_strides(kind, key, frames, values, travel):
            frames = np.ceil(frames).astype(np.int64)
            updates = _update_grid(frames, values, strides)
        filter_control = key.partition("_")[0] if filter_delay else None
        steps = []
        if filter_control == "hz" or (kind == "delay" and key in {"seconds", "seconds_right"}):
            for i, (first, last) in enumerate(zip(frames, frames[1:])):
                if last-first < .001*sample_rate and values[i] != values[i+1] and len(points[i]) == 2:
                    frame = round(last)
                    steps.append((i, frame))
                    # Send the new value at the start of the host block and
                    # tell the DSP which sample in that block applies it.
                    boundary = frame // 16 * 16
                    frames[i:i+2] = np.clip(boundary, frames[max(0, i-1)], frames[min(len(frames)-1, i+2)])
        if mixer and key == "level":
            travel, gain = fader_travel(values, kind == "send")
            curve, = mixer_curve(lambda x: gain(x)[None, ...], frames, travel, points, sample_rate, tempo)
            bind(key, curve, delay=int(kind == "send"))
            continue
        if pan:
            gains = mixer_curve(lambda x: pan_gains(key, x), frames, values, points, sample_rate, tempo)
            for label, lane in zip(PAN_OUTPUTS[key], gains):
                bind(label, chain_slew(lane, frames, sample_rate) if chain else lane)
            continue
        positions = envelope_positions(frames, points, updates)
        oscillator_level = operator and key.startswith("opLevel")
        if (chain and key == "level") or oscillator_level or (operator and key == "opVolume"):
            curve = mixer_level_curve(frames, values, positions, oscillator_level, sample_rate, chain)
            if chain:
                curve = chain_slew(curve, frames, sample_rate, level=True)
        elif kind == "utility" and key == "level" and isinstance(points, ModulationLane):
            curve = np.interp(positions, frames, values)
        elif kind == "utility" and key in ("level", "balance"):
            knobs = [parameters.utility_travel(v) for v in values] if key == "level" else values
            curve = np.interp(positions, frames, knobs)
            # Live applies this four-millisecond sweep to Arrangement edits.
            width = round(.002 * sample_rate)
            curve = smooth_lane(np.pad(curve, (2, width), mode="edge"), width)
            if key == "level":
                curve = np.where(curve < .5, parameters.UTILITY_KNEE*(2*curve)**parameters.UTILITY_POWER,
                                 10**(35*(curve-1)/20))
        elif kind == "utility" and key == "width":
            curve = np.interp(positions, frames, np.sqrt(values))**2
        elif (family in ("compressor", "gate") and key == "threshold") or (kind, key) == ("drum_buss", "trim"):
            curve = np.maximum(low, mixer_level_curve(frames, values, positions, kind == "drum_buss"))
        elif scale:
            curve = scale[1](np.interp(positions, frames, travel))
        elif kind == "redux" and key == "bits":
            curve = np.floor(np.interp(positions, frames, values) + .5)
        elif (((filter_delay or kind == "delay") and key.startswith("sync_division"))
              or (kind in LATENCY_ALIGNED_AUTOMATION and param["step"] == 1)):
            # Faust reports even fractional numeric entries as discrete.
            # Switches and menus advance in integer steps.
            curve = values[np.maximum(0, np.searchsorted(frames, positions, side="right") - 1)]
        elif filter_delay and (filter_control == "milliseconds" or key.startswith("sync_offset")):
            curve = filter_delay_time_curve(frames, values, positions, sample_rate, sync_offset=key.startswith("sync_offset"))
        elif parameters.logarithmic(family, key) and np.all(values > 0):
            curve = np.exp(np.interp(positions, frames, np.log(values)))
        else:
            curve = np.interp(positions, frames, values)
        if updates is not None:
            # Fine truncates to integers, Feedback to whole percent.
            if key.startswith(("opFeedback", "opFine")):
                units = 100 if key.startswith("opFeedback") else 1
                curve = np.floor(units*curve + 1e-12) / units
            curve = controller_curve((updates, curve.astype(np.float32)))
        if reads_ahead(kind, key) and len(curve) > 1:
            curve = curve[1:]
        if steps:
            phase = np.zeros(len(curve)+16, dtype=np.float32)
            for i, frame in steps:
                boundary = int(frames[i+1])
                if boundary == frame//16*16:
                    phase[boundary:boundary+16] = frame % 16
            step_label = f"hz_step_frame_{key[3:]}" if key.startswith("hz_") else key + "_step_frame"
            bind(step_label, phase)
        bind(key, curve)


def control_updates(lane, rate, tempo, *, stepped=False, log=False):
    """Start at the next sample, then advance every 200 frames in local ramp time."""
    beats, values = np.asarray([p[:2] for p in lane]).T
    if not valid_times(beats):
        raise ValueError("automation requires ordered, nonnegative beat times")
    frames = control_frames(beats, rate, tempo)
    knots = np.ceil(frames).astype(int)
    if stepped:
        return knots, values
    updates = _update_grid(knots, values, repeat(CONTROL_INTERVAL))
    levels = _sample_curve(lane, frames, values, updates, log=log, stride=CONTROL_INTERVAL)

    # A ramp ends after its whole-frame duration. A simultaneous step
    # instead takes the final value at the new knot.
    durations = np.floor(np.round(np.diff(beats) * (60 * rate / tempo), 8)).astype(int)
    spans = np.diff(knots, append=knots[-1]+1)
    ramps = np.flatnonzero((np.diff(values) != 0) & (spans[:-1] > 0) & (spans[1:] > 0))
    ends = knots[ramps+1]
    updates[updates.searchsorted(ends)] = np.minimum(ends, knots[ramps] + durations[ramps])
    return updates, levels


def _rack_ramps(events, gains, slew, stage, dormant=None):
    """Finish each ramp before taking the latest pending target."""
    initial = previous = gains[0]
    ramps = [(0, 0, initial)]
    ready = 0
    for i in range(1, len(events)):
        target = gains[i]
        wake = dormant is not None and dormant[i]
        if target == previous and not wake:
            continue
        start = events[i] if wake else max(ready, events[i])
        # The input gate keeps ticking at 1 ms intervals while away
        # from its starting state. Output fades have their own clock.
        if stage == "input" and previous != initial:
            start += (ready - start) % slew
        if i+1 < len(events) and (start > events[i+1] or (stage != "output" and start == events[i+1])):
            continue
        settled = start == ready and abs(target - previous) < .001
        ready = start if wake or (stage == "output" and settled) else start + slew
        ramps.append((start, ready, target))
        previous = target
    return tuple(map(np.asarray, zip(*ramps)))


def activator_curve(chain, rate, tempo):
    bounds = chain.get("activator_range")
    events, states = control_updates(chain["activator"], rate, tempo, stepped=not bounds)
    if bounds:
        states = parameters.in_range(states, bounds).astype(float)
    return _ramp_curve(*_rack_ramps(events, states, round(rate*.001), "activator"))


def selector_curves(rack, zone, rate, tempo):
    events, selector = control_updates(rack["selector_lane"], rate, tempo)
    entry, level = np.asarray([selector_levels(rack, zone, value) for value in selector]).T
    slew = round(rate*.001)
    before = after = dormant = None
    if rack["kind"] == "audio_rack" and not np.all(entry == 1):
        ramps = _rack_ramps(events, entry, slew, "input")
        before = _ramp_curve(*ramps)
        if entry[0] == 0:
            # An initially silent chain can sleep after 32 silent frames.
            # It wakes at the new output gain while the input fades up.
            starts, ends, gains = ramps
            prior = np.maximum(0, starts.searchsorted(events)-1)
            dormant = (gains[prior] == 0) & ((prior == 0) | (events > ends[prior] + 32))
    if not np.all(level == 1):
        after = _ramp_curve(*_rack_ramps(events, level, slew, "output", dormant))
    return before, after
