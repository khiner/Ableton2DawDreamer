"""Interpolate saved parameter envelopes onto Faust control lanes."""

import math

import numpy as np

from .midi import CLIP_CONTROLLERS


LATENCY_ALIGNED_AUTOMATION = {"corpus", "drum_buss", "dynamic_tube", "dynamic_tube_hq", "erosion"}
FAUST_DISCRETE_EFFECTS = LATENCY_ALIGNED_AUTOMATION | {
    "glue", "glue_sc", "glue_os", "glue_sc_os", "pedal", "pedal_hq", "resonators",
}
MIXER_ENVELOPE_FLOOR_DB = -69.9999
LOG_CONTROLS = {
    "utility": {"level"},
    "channel_eq": {"hz", "low", "mid", "high", "level"},
    "auto_filter": {"hz"},
    "resonators": {"filter_hz"},
    "drum_buss": {"boom_hz", "damp_hz", "gain"},
    "erosion": {"frequency_hz"},
    "dynamic_tube": {"attack_ms", "release_ms"},
    "operator_fm": {"opCutoff"},
    "filter_delay": {"level", "dry", "hz"},
}


def erosion_strides(frames, values):
    # A frequency sweep advances by 0.1% of the log knob range per
    # update, with at least 200 samples between updates.
    for span, start, end in zip(np.diff(frames), values, values[1:]):
        if not (0 < start and 0 < end and math.isfinite(start + end + span)):
            raise ValueError("invalid Erosion frequency sweep")
        steps = 1000 * abs(math.log(end / start)) / math.log(18000 / 20)
        yield max(200, round(span / max(1, steps)))


def effect_automation_block(effects, tempo, rate):
    # DawDreamer updates Faust parameters at host block boundaries.
    block = 128
    frames_per_beat = 60 * rate / tempo
    for effect in effects:
        lanes = effect.get("automation")
        if not lanes:
            continue
        block = min(block, 16)
        if effect["kind"] in FAUST_DISCRETE_EFFECTS:
            for label, points in lanes.items():
                frames = (p[0] * frames_per_beat for p in points if math.isfinite(p[0]))
                knots = (round(frame) if label == "clock_reset" else math.ceil(frame) for frame in frames)
                block = math.gcd(block, *knots)
                if effect["kind"] == "erosion" and label == "frequency_hz":
                    frames = np.ceil([p[0] * frames_per_beat for p in points])
                    block = math.gcd(block, *erosion_strides(frames, [p[1] for p in points]))
        if block == 1:
            break
    return block


def control_values(controls, lanes, key, default=0):
    yield controls.get(key, default)
    yield from (point[1] for point in (lanes or {}).get(key, ()))


def mixer_has_gain(level, points):
    if not points:
        return level > 0
    floor = 10 ** (MIXER_ENVELOPE_FLOOR_DB / 20)
    return any(point[1] > floor for point in points)


def smooth_operator_lane(curve, rate):
    # Two centered 4 ms averages reproduce the quadratic approach to a
    # discontinuity in Live's saved Operator gain automation.
    width = max(1, round(.004 * rate))
    for _ in range(2):
        padded = np.pad(curve, ((width - 1)//2, width//2), mode="edge")
        summed = np.cumsum(np.insert(padded, 0, 0.), dtype=np.float64)
        curve = (summed[width:] - summed[:-width]) / width
    return curve


def mixer_level_curve(frames, values, positions, send, smooth_rate=None):
    """Interpolate in Live fader travel, including the extended low-gain region."""
    # The input floor to unity ramp in Mixer Fader and Send defines this scale.
    slope, knee, curvature = (40, .405, 200) if send else (34, .477, 144)
    top = max(1, 1 + 20 * math.log10(max(1, values.max())) / slope)
    travel = np.append(np.linspace(0, knee, 65), top)
    db = slope * (travel - 1) - curvature * np.maximum(0, knee - travel) ** 2
    if send:
        db = np.maximum(db, -70 + 1e-5 * travel)
    else:
        db -= 3.2 * np.maximum(0, 1 - travel / .045) ** 2
    db[0] = -70
    point_db = 20 * np.log10(np.maximum(.0003162277571, values))
    point_travel = np.where(point_db <= MIXER_ENVELOPE_FLOOR_DB, 0, np.interp(point_db, db, travel))
    position = np.interp(positions, frames, point_travel)
    if smooth_rate:
        position = smooth_operator_lane(position, smooth_rate)
    gain = 10 ** (np.interp(position, travel, db) / 20)
    return np.where(position == 0, 0, gain)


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
    "operator_fm": CLIP_CONTROLLERS.keys() | {"opCutoff", "opResonance"} | {
        f"op{field}{i}" for field in ("Level", "Feedback", "Coarse", "Fine") for i in range(4)
    },
    "collision": CLIP_CONTROLLERS.keys() | {"malletVolume", "malletStiffness", "noiseVolume", "volume1", "volume2", "level"},
    "corpus": {"frequency"},
}


def operator_lane_stride(key, rate):
    if key.startswith("opCoarse"):
        # Ratio Coarse holds intermediate settings for about 31.2 ms.
        return max(1, int(.0312*rate))
    if key.startswith(("opFine", "opFeedback")):
        return 200
    return 0


def controller_curve(events, slew_frames=0):
    frames, levels = events
    length = frames[-1] + slew_frames + 1
    durations = np.diff(frames, append=length)
    if not slew_frames:
        durations[0] += frames[0]
        return np.repeat(levels, durations)
    # A pressure event starts a 20 ms linear ramp from the current level,
    # including when an event interrupts a ramp already in progress.
    curve = np.zeros(length, dtype=np.float32)
    current = 0.
    for start, duration, target in zip(frames, durations, levels):
        elapsed = np.arange(duration)
        curve[start:start + duration] = current + (target-current)*np.minimum(1, elapsed/slew_frames)
        current += (target-current)*min(1, duration/slew_frames)
    return curve


def automate(processor, name, kind, params, automation, *, tempo, rate, sample_rate,
             bend=None, drift_controllers=None, frame_offset=0, output_offset=0):
    if not automation:
        return
    operator = kind == "operator_fm"
    filter_delay = kind.startswith("filter_delay")
    family = kind.removesuffix("_sidechain").removesuffix("_hq").removesuffix("_multi")
    logarithmic = LOG_CONTROLS.get(family, ())
    for key, points in automation.items():
        param = params.get(key)
        if param is None:
            if key in PRUNABLE_CONTROLS.get(kind, ()):
                continue
            raise ValueError(f"{name}: unknown {kind} automation control {key}")
        events = drift_controllers.get(key) if drift_controllers else None
        pitch_bend = events is None and key == "opHostPitchBend" and bend is not None
        if pitch_bend:
            events = bend[0] * (sample_rate // rate), bend[1]
        if events is not None:
            slew = round(.020 * sample_rate) if key == "driftHostPressure" else 0
            if not processor.set_automation(param["name"], controller_curve(events, slew)):
                failure = "could not schedule pitch bend" if pitch_bend else f"failed to automate {key}"
                raise ValueError(f"{name}: {failure}")
            continue
        beats, values = np.asarray([p[:2] for p in points], dtype=np.float64).T
        if (not np.isfinite(beats).all() or not np.isfinite(values).all()
                or beats[0] < 0 or np.any(beats[1:] < beats[:-1])
                or values.min() < param["min"] or values.max() > param["max"]):
            raise ValueError(f"{name}: invalid automation for {key}")
        stride = operator_lane_stride(key, rate) if operator else 0
        frames = beats * (60 * (rate if stride else sample_rate) / tempo) + frame_offset
        frequency_lane = kind == "erosion" and key == "frequency_hz"
        if key == "clock_reset":
            frames = np.rint(frames)
        elif output_offset and key != "active" and not frequency_lane:
            frames += output_offset
        updates = None
        if stride or frequency_lane:
            oversampling = sample_rate // rate
            frames = np.ceil(frames).astype(np.int64) * oversampling
            strides = (erosion_strides(frames, values) if frequency_lane
                       else [stride * oversampling] * (len(frames) - 1))
            moving = [np.arange(left + step, right, step) for left, right, first, last, step
                      in zip(frames, frames[1:], values, values[1:], strides) if first != last]
            # Interpolate these actual update frames before holding each value.
            updates = np.unique(np.concatenate(([0], frames, *moving)))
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
        positions = envelope_positions(frames, points, updates)
        oscillator_level = operator and key.startswith("opLevel")
        if (kind in ("mixer", "send") and key == "level") or oscillator_level or (operator and key == "opVolume"):
            curve = mixer_level_curve(frames, values, positions, kind == "send" or oscillator_level,
                                      sample_rate if operator else None)
        elif kind == "drum_buss" and key == "trim":
            # Input Trim shares Live's send-fader taper but bottoms out at −70 dB.
            curve = np.maximum(param["min"], mixer_level_curve(frames, values, positions, True))
        elif ((kind, key) in {("channel_eq", "highpass"), ("delay", "freeze"), ("reverb", "freeze")}
              or (filter_delay and key.startswith("sync_division"))
              or (kind in FAUST_DISCRETE_EFFECTS and param["isDiscrete"])):
            curve = values[np.maximum(0, np.searchsorted(frames, positions, side="right") - 1)]
        elif filter_delay and (filter_control == "milliseconds" or key.startswith("sync_offset")):
            curve = filter_delay_time_curve(frames, values, positions, sample_rate, sync_offset=key.startswith("sync_offset"))
        elif (filter_control or key) in logarithmic and np.all(values > 0):
            curve = np.exp(np.interp(positions, frames, np.log(values)))
        else:
            curve = np.interp(positions, frames, values)
        if updates is not None:
            if key.startswith("opFeedback"):
                # The interpolated Feedback knob truncates to whole percent.
                curve = np.floor(100*curve + 1e-12) / 100
            elif key.startswith("opFine"):
                curve = np.floor(curve + 1e-12)
            curve = controller_curve((updates, curve.astype(np.float32)))
        if steps:
            phase = np.zeros(len(curve)+16, dtype=np.float32)
            for i, frame in steps:
                boundary = int(frames[i+1])
                if boundary == frame//16*16:
                    phase[boundary:boundary+16] = frame % 16
            step_label = f"hz_step_frame_{key[3:]}" if key.startswith("hz_") else key + "_step_frame"
            if not processor.set_automation(params[step_label]["name"], phase):
                raise ValueError(f"{name}: failed to schedule step for {key}")
        if not processor.set_automation(param["name"], curve.astype(np.float32, copy=False)):
            raise ValueError(f"{name}: failed to automate {key}")
