"""Construct polyphonic Faust instruments in a relocated render project."""

import math
import re
from pathlib import Path
from ctypes import c_float

from . import ROOT, dsp_file, operator_source, operator_voices, racks


def piecewise(value, points, outputs):
    """Interpolate and extend the outside segments of an increasing marker map."""
    import numpy as np

    value = np.asarray(value)
    indices = np.clip(np.searchsorted(points, value) - 1, 0, len(points) - 2)
    output_start = outputs[indices]
    return output_start + (value - points[indices]) * (
        (outputs[indices + 1] - output_start) / (points[indices + 1] - points[indices])
    )


def warp_frames(device, frames, rate):
    import numpy as np

    source, target = np.asarray(device["warp_map"]).T
    return piecewise(np.asarray(frames) / rate, source, target) * rate


def repitch_sample(data, source_markers, warp_markers, start, begin, length, rate, grid):
    """Read a piecewise warp map with Live's marker crossfades."""
    import numpy as np

    time = (begin + np.arange(length)) / rate
    frames = np.arange(data.shape[1])

    def read(seconds):
        position = seconds * rate - start
        return np.asarray([np.interp(position, frames, channel) for channel in data])

    output = read(piecewise(time, warp_markers, source_markers))
    speeds = np.diff(source_markers) / np.diff(warp_markers)
    origin = begin / rate
    transitions = {}
    for index, marker in enumerate(warp_markers[1:-1], 1):
        if marker <= origin or math.isclose(speeds[index - 1], speeds[index], rel_tol=1e-9):
            continue
        tick = math.ceil((marker - origin) / grid - 1e-12)
        transitions[tick] = (transitions.get(tick, (index, index))[0], index)
    for tick, (first, last) in transitions.items():
        # Markers that reach the same grid boundary share a single fade from
        # the outgoing segment to the last incoming segment.
        finish = origin + tick * grid
        duration = .012 / speeds[last]
        fade_start = finish - duration
        lo, hi = np.searchsorted(time, (min(warp_markers[first], fade_start), finish))
        window = time[lo:hi]
        weight = np.clip((window - fade_start) / duration, 0, 1)
        old = read(source_markers[first] + (window - warp_markers[first]) * speeds[first - 1])
        new = read(source_markers[last] + (window - warp_markers[last]) * speeds[last])
        output[:, lo:hi] = old + (new - old) * weight
    return output.astype(np.float32)


def operator_carrier_tail(controls, notes=None):
    """Bound audible envelopes over keys and velocities scheduled on the track."""
    key_range = (0, 127)
    velocity_range = (0, 127)
    if notes:
        key_range = (min(n[0] for n in notes), max(n[0] for n in notes))
        velocity_range = (min(n[1] for n in notes), max(n[1] for n in notes))
    key_scale = max(2 ** (3 * controls["opEnvKeyTime"] * (70-key)/64) for key in key_range)
    time_scale = 2 ** (3 * controls["opEnvTime"])
    longest = 0
    for i in operator_voices.active_carriers(controls):
        velocity_scale = max(2 ** (8 * (.55-v/127) * controls[f"opVelocityTime{i}"])
                             for v in velocity_range)
        seconds = controls[f"opRelease{i}"] * time_scale
        if controls[f"opLoopMode{i}"] == 4:
            seconds += (controls[f"opAttack{i}"] + controls[f"opDecay{i}"]) * time_scale
        longest = max(longest, seconds * key_scale * velocity_scale)
    return longest + .001


def sample_envelope_scale(depth, velocity):
    return 2 ** (8 * depth * (70 - velocity) / 127)


def sample_release(controls, velocities=(0, 127)):
    release = controls.get("release", 0)
    if controls.get("ampEnvMode") == 4:
        release += controls["attack"] + controls["decay"]
    depth = controls.get("ampEnvVelocityTime", 0)
    if depth:
        return release * max(sample_envelope_scale(depth, v) for v in velocities)
    return release


def sample_retrigger_tail(controls, velocity, held_seconds):
    scale = sample_envelope_scale(controls["ampEnvVelocityTime"], velocity)
    attack = controls["attack"] * scale
    decay = controls["decay"] * scale
    trigger = controls.get("ampEnvMode") == 4
    elapsed = min(held_seconds, attack+decay) if trigger else held_seconds
    # The replacement fade is unnecessary once the old envelope is inaudible.
    level = min(1, elapsed / max(1e-6, attack))
    if elapsed > attack:
        decay_shape = 8.75 * controls["decaySlope"]
        phase = min(1, (elapsed - attack) / max(1e-6, decay))
        shaped = (math.expm1(-decay_shape * phase) / math.expm1(-decay_shape)
                  if abs(decay_shape) > .001 else phase)
        level = 1 - (1 - controls["sustain"]) * shaped
    if level <= .001:
        return 0
    threshold = .001 / level
    shape = 9.17 * controls["releaseSlope"]
    fraction = (-math.log(threshold + (1 - threshold) * math.exp(-shape)) / shape
                if abs(shape) > .001 else 1 - threshold)
    return max(0, min(1, fraction) * controls["release"] * scale - (held_seconds-elapsed))


def instrument_tail(device, root, lowest_pitch=0, *, notes=None, sample_rate=None):
    controls = device["controls"]
    if device["kind"] == "operator_fm":
        matrix_time = abs(controls.get("opMatrixKeyTime", 0)) + abs(controls.get("opMatrixVelocityTime", 0))
        for source, lane in (("Pressure", "opHostChannelPressure"), ("Bend", "opHostPitchBend"),
                             ("Wheel", "opHostModWheel")):
            points = device.get("automation", {}).get(lane, ())
            amount = controls.get(f"opMatrix{source}Time", 0)
            values = [0, *(value for _, value in points)]
            if source == "Pressure":
                values = [2*value-1 for value in values]
            matrix_time += max(0, *(amount*value for value in values))
        if controls.get("opPitchBTarget") == 23:
            depth = abs(controls.get("opPitchBDepth", 0))
            peak = max(abs(controls.get(f"opEnv{stage}Level0", 0))
                       for stage in ("Attack", "Decay", "Sustain", "Release"))
            matrix_time += depth*peak/48
        if controls.get("opLfoSecondaryTarget") == 23:
            depth = abs(controls.get("opLfoSecondaryDepth", 0))
            # Matrix and pitch-envelope routes can raise the live LFO amount to unity.
            amount = 1 if controls.get("opLfoDepth", 0) else 0
            peak = max(controls.get(f"opEnv{stage}Level2", 0)
                       for stage in ("Attack", "Decay", "Sustain", "Release"))
            matrix_time += depth*amount*peak
        scale = 2 ** (3 * matrix_time)
        release = device["release_seconds"]
        if "opEnvKeyTime" in controls:
            release = operator_carrier_tail(controls, notes)
        return release * scale + device.get("filter_tail_seconds", 0)
    if device["kind"] == "analog":
        def tail(i):
            decay = controls[f"decay{i}"]
            attack = controls[f"attack{i}"]*2**(4*controls[f"attackVelocity{i}"]*64/63)
            return controls[f"release{i}"] + (attack + decay if controls[f"freeRun{i}"] else 0)
        release = max((tail(i+2) for i in (1,2) if controls[f"amplifier{i}"]), default=0)
        return release + controls["delay"]*(controls["unison"]-1)
    if "sample" not in device:
        return controls["release"] * 2
    filter_tail = 0
    if controls.get("filterMode") or controls.get("simpleFilter"):
        filter_q = (2 / 3) * 1.5 ** (5 * controls["filterRes"])
        cutoff = controls["filterHz"]
        if controls.get("drumModTarget") == 0:
            cutoff = max(5, cutoff * 2 ** (-8 * abs(controls["drumModAmount"])))
        filter_tail = 8 * max(1, filter_q) / (math.pi * cutoff)
    if device.get("sample_dsp") == "sample_gate" and "slices" not in device:
        velocities = [n[1] for n in notes] if notes else (0, 127)
        return sample_release(controls, velocities) + filter_tail
    if sample_rate is None:
        import soundfile as sf

        sample_rate = sf.info(Path(root) / device["sample"]).samplerate
    if "warp_map" in device:
        begin, end = warp_frames(device, (device["start"], device["end"]), sample_rate)
        return (end - begin) / sample_rate + filter_tail + 0.001
    duration = (device["end"] - device["start"]) / sample_rate
    def pitch_duration():
        return 2 ** ((device["root_key"] - device["transpose"] - lowest_pitch) / 12)

    if "warp_speed" not in device:
        duration *= pitch_duration()
    if "slices" in device:
        if not device.get("slice_through"):
            points = device["slices"]
            duration = max(b - a for a, b in zip(points, points[1:])) / sample_rate
        duration *= 2 ** (-device["transpose"] / 12)
    if device["kind"] == "drum_sampler":
        envelope = (controls["decay"] if controls.get("drumGate")
                    else sum(controls[p] for p in ("attack", "hold", "decay")))
        if controls.get("drumModTarget") in (1, 2, 3):
            envelope *= 2 ** (4 * abs(controls["drumModAmount"]))
        if controls.get("pitchEnvelope") and not controls.get("drumGate"):
            envelope *= pitch_duration()
        effect = int(controls.get("drumEffect", 0))
        if effect == 1:
            stretch = controls["drumEffectAmount"]
            if controls.get("drumModTarget") == 4:
                stretch *= 2 ** (4 * abs(controls["drumModAmount"]))
            duration *= stretch
        elif effect in (2, 3, 6, 8, 9):
            duration = envelope
        duration = min(duration, envelope)
    # A replacement trigger can wait behind the preceding hit's 1 ms fade.
    return duration / device.get("warp_speed", 1) + filter_tail + 0.001


def drum_trigger_buffer(notes, tempo, rate):
    """Schedule one read-head trigger with its own note-off time."""
    import numpy as np

    frames_per_beat = 60 * rate / tempo
    def frame(beat):
        return math.ceil(math.nextafter(beat * frames_per_beat, -math.inf))

    starts = [frame(note[2]) for note in notes]
    if len(set(starts)) != len(starts):
        raise ValueError("Drum Sampler triggers occupy the same output sample")
    result = np.zeros((3, max(starts, default=0)+1), dtype=np.float32)
    for begin, (pitch, velocity, start, duration) in zip(starts, notes, strict=True):
        end = max(begin + 1, frame(start + duration))
        result[:, begin] = 440 * 2 ** ((pitch-69)/12), velocity/127, end-begin
    return result


def layer_notes(layer, notes):
    """Select notes within the saved inclusive key and velocity zones."""
    low, high = layer.get("keys", (0, 127))
    quiet, loud = layer.get("velocities", (1, 127))
    return [note for note in notes if low <= note[0] <= high and quiet <= note[1] <= loud]


def validate_instrument_notes(device, notes, tempo=60, *, end_beat=None):
    """Check beat-timed note schedules. A tempo of 60 makes each beat one second."""
    if "chains" in device:
        from .midi import UnboundedNoteEcho
        try:
            active = list(racks.branches(device, notes, tempo, end_beat, None))
        except UnboundedNoteEcho:
            active = racks.branches(device, notes, tempo, end_beat, end_beat)
        for chain, selected, _ in active:
            validate_instrument_notes(chain["instrument"], selected, tempo, end_beat=end_beat)
        return
    if device.get("mono_schedule") or device["kind"] in ("operator", "operator_fm", "sfizz"):
        return
    if "sample_layers" in device:
        for layer in device["sample_layers"]:
            validate_instrument_notes(layer, layer_notes(layer, notes), tempo)
        return
    notes = sorted(notes, key=lambda n: n[2])
    if device["kind"] in ("simpler", "drum_sampler") and "sample_dsp" not in device:
        for left, right in zip(notes, notes[1:]):
            if left[2] == right[2]:
                start = right[2]
                raise ValueError(f'{device["kind"]}: simultaneous triggers at {start}')
        return
    gated_sample = device.get("sample_dsp") == "sample_gate"
    active = []
    for pitch, velocity, start, duration in notes:
        threshold = start + 1e-10
        active = [voice for voice in active if voice[2] > threshold]
        if len(active) >= device["voices"] or any(key == pitch and held > threshold for key, held, _ in active):
            raise ValueError(
                f'{device["kind"]}: pitch {pitch} at {start} requires retrigger or voice stealing'
            )
        end = start + duration
        release = sample_release(device["controls"], (velocity,)) if gated_sample else 0
        active.append((pitch, end, end + release * tempo / 60))


def mono_control_buffer(notes, tempo, rate, settings, tail):
    """Build sample-timed frequency, velocity and gate lanes with high, low or last-note priority."""
    import numpy as np

    seconds_per_beat = 60 / tempo
    events = {}
    for index, (pitch, velocity, start, duration) in enumerate(notes):
        begin = round(start * seconds_per_beat * rate)
        end = max(begin + 1, round((start + duration) * seconds_per_beat * rate))
        events.setdefault(begin, ([], []))[1].append((index, pitch, velocity))
        events.setdefault(end, ([], []))[0].append(index)
    stop = max(events, default=0) + math.ceil(tail * rate) + 1
    lanes = np.zeros((3, stop), dtype=np.float32)
    glide = round(settings["glide"] * rate)
    curve = settings.get("glide_curve", 1)
    linear_hz = settings.get("linear_hz", False)
    priority = settings.get("priority", 2)
    held = {}
    current = None
    previous_velocity = 0
    played = False

    # Interpolate in Hz for Analog and in semitones for the other synths.
    def hz(key):
        return 440 * np.exp2((key - 69) / 12)

    origin = target_pitch = position = hz(60) if linear_hz else 60
    slide_start = 0
    boundaries = sorted({0, stop, *events})
    for start, end in zip(boundaries, boundaries[1:]):
        offs, ons = events.get(start, ((), ()))
        for note in offs:
            held.pop(note, None)
        overlapping = current is not None and bool(held)
        for index, pitch, velocity in ons:
            held[index] = (pitch, velocity)
        if held and priority != 2:
            target = (max if priority == 0 else min)(held, key=lambda i: held[i][0])
        else:
            target = next(reversed(held), None)
        retrigger = False
        transition = target != current and target is not None
        if transition:
            pitch, previous_velocity = held[target]
            glide_from_previous = overlapping or (settings.get("always") and played)
            target_pitch = hz(pitch) if linear_hz else pitch
            origin = position if glide and glide_from_previous else target_pitch
            played = True
            slide_start = start
            retrigger = current is not None and (not overlapping or not settings["legato"])
        current = target
        # Include the boundary so an interrupted slide resumes at its exact pitch.
        phase = np.minimum((np.arange(start, end + 1) - slide_start) / max(1, glide), 1) ** curve
        if settings.get("exponential"):
            phase = 1 - np.exp(-10*phase)
        pitches = origin + phase * (target_pitch - origin)
        position = pitches[-1]
        lanes[0, start:end] = pitches[:-1] if linear_hz else hz(pitches[:-1])
        lanes[1, start:end] = previous_velocity / 127
        if current is not None:
            lanes[2, start + int(retrigger):end] = 1
            if transition and overlapping and not retrigger and settings.get("phase_reset"):
                lanes[2, start] = 2
    return lanes


def poly_glide_buffer(notes, tempo, rate):
    """Hold the most recent overlapping pitch as a shared note-on input."""
    import numpy as np

    scale = 60 * rate / tempo
    by_onset = {}
    for pitch, _, start, duration in notes:
        by_onset.setdefault(start, []).append((pitch, start + duration))
    onsets = sorted(by_onset)
    frames = [max(0, round(beat*scale) - 1) for beat in onsets]
    lane = np.zeros((1, max(frames, default=0) + 2), dtype=np.float32)
    latest_pitch = 60
    last_end = 0.
    for index, (beat, frame) in enumerate(zip(onsets, frames)):
        next_frame = frames[index+1] if index+1 < len(frames) else len(lane[0])
        if last_end > beat:
            lane[0, frame:next_frame] = 440*2**((latest_pitch-69)/12)
        latest_pitch = by_onset[beat][-1][0]
        last_end = max(last_end, *(end for _, end in by_onset[beat]))
    return lane


def sample_glide_buffers(notes, tempo, rate, settings, tail, *, retrigger_controls=None):
    """Allocate independent voices so an overlapping glide can start a new sample."""
    import numpy as np

    sample_per_beat = 60 * rate / tempo
    glide = max(1, round(settings["glide"] * rate))
    tail_frames = max(1, math.ceil(tail * rate))
    groups = []
    previous = None
    releases = {}
    for pitch, velocity, start, duration in sorted(notes, key=lambda note: note[2]):
        begin = round(start * sample_per_beat)
        end = max(begin + 1, round((start + duration) * sample_per_beat))
        if retrigger_controls is not None:
            replacement = round(0.001 * rate) + 1
            if begin < releases.get(pitch, 0):
                begin += replacement
                end = max(begin + 1, end)
            release = sample_retrigger_tail(retrigger_controls, velocity, (end-begin)/rate)
            releases[pitch] = end + round(release * rate)
        origin = previous[0] if settings["glide"] and previous and begin < previous[1] else pitch
        for group in groups:
            if group[-1][4] < begin:
                break
        else:
            group = []
            groups.append(group)
        group.append((pitch, velocity, begin, end, end + tail_frames, origin))
        previous = (pitch, end)
    for group in groups:
        lanes = np.zeros((3, group[-1][4] + 1), dtype=np.float32)
        for pitch, velocity, begin, end, stop, origin in group:
            phase = np.minimum(1, np.arange(stop - begin) / glide)
            lanes[0, begin:stop] = 440*np.exp2((origin + (pitch - origin)*phase - 69)/12)
            lanes[1, begin:stop] = velocity/127
            lanes[2, begin:end] = 1
        yield lanes


def analog_source(source, device):
    """Bind saved knobs as constants so Faust can omit unused oscillators and filters."""
    definitions = []
    for key, value in device["controls"].items():
        match = re.fullmatch(r"([a-zA-Z]+)([1-4]?)", key)
        if not match or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"invalid Analog parameter {key}")
        label, index = match.groups()
        target = f"{label}({index})" if index else label
        definitions.append(f"{target} = {value};")
    glide = float(device.get("poly_glide", 0))
    definitions.append(f"glide = {glide};")
    if device.get("mono_schedule"):
        entry = "process(f,v,g) = synth(f,v,g,0);"
    elif glide:
        entry = "process(prior) = synth(freq,gain,gate,prior);"
    else:
        entry = "process = synth(freq,gain,gate,0);"
    return "p = environment {\n" + "\n".join(definitions) + "\n};\n" + source + entry


def make_instrument(engine, name, device, root, rate, *, neutral_unrouted_hosts=False):
    root = Path(root)
    proc = engine.make_faust_processor(name)
    proc.compile_flags = [*proc.compile_flags, "-I", str(ROOT)]
    kind = device["kind"]
    sample_dsp = device.get("sample_dsp", "sample")
    sample_rate = None
    drum_triggers = kind == "drum_sampler" and (device["controls"].get("drumGate") or device.get("drum_host_triggers"))
    scheduled = bool(device.get("mono_schedule") or device.get("sample_host_voices") or drum_triggers)
    # Samplers use a single shared playback head. MIDI voices emit triggers only.
    if scheduled or device.get("explicit_voice"):
        proc.num_voices = 0
    elif kind in ("simpler", "drum_sampler") and "sample_dsp" not in device:
        proc.num_voices = 128
    elif "sample_dsp" in device:
        proc.num_voices = max(2, device["voices"])
    else:
        proc.num_voices = device["voices"]
    # DawDreamer 0.9.0 does not propagate grouped controls to a single voice.
    proc.group_voices = proc.num_voices > 1
    # A stereo FM voice can go quiet during release and become audible again.
    # Dynamic Faust voices may reclaim it during that quiet interval.
    proc.dynamic_voices = kind not in ("operator_fm", "analog")
    params = dict(device["controls"])
    drift_mode = device.get("drift_voice_mode")
    if drift_mode or (kind == "drift" and device.get("mono_schedule")):
        params.pop("polyPhaseReset", None)
    if "sample" in device:
        import numpy as np
        import soundfile as sf

        with sf.SoundFile(root / device["sample"]) as source:
            sample_rate = source.samplerate
            start, end = device["start"], device["end"]
            if not 0 <= start < end <= len(source) or source.channels not in (1, 2):
                raise ValueError(f"invalid sample region [{start},{end}) or channel count in {source.name}")
            reverse = kind == "simpler" and device.get("reverse", False)
            loop = params.get("loopFrames", 0)
            crossfade = int(round(loop * min(0.5, params.get("loopFade", 0)))) if reverse else 0
            read_start = max(0, start-crossfade)
            source.seek(read_start)
            data = source.read(end - read_start, dtype="float32", always_2d=True).T
            if reverse:
                data = data[:, ::-1]
            if source.channels == 1:
                data = np.repeat(data, 2, axis=0)
            slices = device.get("slices")
            boundaries = slices if slices is not None else (start, end)
            warp_speed = device.get("warp_speed", 1)
            rate_ratio = sample_rate / rate
            through = device.get("slice_through")
            if "warp_map" in device:
                markers = warp_frames(device, boundaries, sample_rate)
                if "warp_classic" in device:
                    offset, fraction, loop_fraction = device["warp_classic"]
                    begin, finish = markers
                    span = finish - begin
                    markers = [begin + offset * span, begin + min(1, offset + fraction) * span]
                    if loop_fraction:
                        params["loopFrames"] = max(1, round((markers[1] - markers[0]) * loop_fraction))
                elif loop:
                    loop_begin = warp_frames(device, end - loop, sample_rate)
                    params["loopFrames"] = max(1, round(markers[-1] - loop_begin))
                src_markers, warp_markers = np.asarray(device["warp_map"]).T
                parts = []
                for begin, finish in zip(markers, markers[1:]):
                    length = round((markers[-1] if through else finish) - begin)
                    if length < 1:
                        raise ValueError(f"{name}: a warped sample region is shorter than one sample")
                    parts.append(repitch_sample(data, src_markers, warp_markers, start, begin, length,
                                                sample_rate, device.get("warp_grid_seconds", .0625)))
                params["warpSpeed"] = rate_ratio
            else:
                if reverse and slices is not None:
                    # Reverse slice keys retain marker order. The first key
                    # plays backward from the adjacent boundary.
                    length = data.shape[1]
                    starts = [length - 1 - (frame - start) for frame in boundaries[:-1]]
                    starts[0] = length - (boundaries[1] - start)
                    regions = ((index, index + high - low)
                               for index, low, high in zip(starts, boundaries, boundaries[1:]))
                elif reverse:
                    regions = ((0, None),)
                else:
                    regions = ((a-start, b-start) for a, b in zip(boundaries, boundaries[1:]))
                parts = [np.ascontiguousarray(data[:, a:None if through else b]) for a, b in regions]
            proc.set_soundfiles({"wave": parts})
            if "warp_speed" in device:
                params["warpSpeed"] = rate_ratio * warp_speed
            if slices is not None:
                params["sliceSpeed"] = rate_ratio * 2 ** (device["transpose"] / 12) * warp_speed
            key = device["root_key"] - device["transpose"]
            params.update(
                rootHz=440 * 2 ** ((key - 69) / 12) * rate / sample_rate,
            )
        if sample_dsp == "sample":
            params.update(drum=int(kind == "drum_sampler"), edgeFrames=0.01 * sample_rate, sourceRate=sample_rate)
        kind = sample_dsp
    elif kind not in ("operator", "operator_fm", "drift", "analog"):
        raise ValueError(f"unknown instrument {kind}")
    proc.release_length = instrument_tail(device, root, sample_rate=sample_rate)
    dsp = dsp_file(kind)
    explicit = device.get("explicit_voice")
    specialize_source = (kind in ("drift", "operator_fm") or (kind == "operator" and explicit)
                         or drum_triggers or (kind == "sample_gate" and scheduled))
    source = dsp.read_text(encoding="utf-8") if specialize_source else ""
    if kind == "operator" and explicit:
        source = source.replace("process = operatorVoice(freq,gain,gate);",
                                "process(f,v,g,a) = operatorVoice(f,v,g) : _,! : *(a) <: _,_;")
    elif kind == "drift":
        # Let Faust eliminate the dependency graph for absent routes.
        disabled = [f"matrixAmount({slot}) = 0;\n    " for slot in range(1, 4)
                    if f"matrixAmount{slot}" not in params]
        source = source.replace("matrixAmount(i) =", "".join(disabled) + "matrixAmount(i) =")
        entry = None
        if drift_mode in ("unison", "stereo"):
            entry = f"process = {drift_mode}Stack(freq,gain,gate) : *(1024),*(1024);"
            source = source.replace("effect = _,! <: _,_;", "effect = /(1024),/(1024);")
        elif drift_mode == "mono":
            entry = "process = monoStack <: _,_;"
        elif device.get("mono_schedule"):
            entry = "process(f,v,g) = driftVoice(f,v,g,0) : _,! <: _,_;"
        if entry:
            source = source.replace("process = driftVoice(freq,gain,gate,polyPhaseReset);", entry)
    elif drum_triggers:
        start = source.index("process = trigger*freq")
        finish = source.index("readHead(hz,vel,noteFrames)", start)
        source = source[:start] + "process = readHead;\n" + source[finish:]
    elif kind == "sample_gate" and scheduled:
        source = source.replace("process = playableVoice(freq,gain,gate,0) : *(voiceScale),*(voiceScale);",
                                "process(f,v,g) = playableVoice(f,v,g,1);")
    elif kind == "operator_fm":
        global_library = (ROOT / "operator_global.lib").read_text(encoding="utf-8")
        glide = device.get("poly_glide")
        if glide:
            params["opGlideSeconds"] = glide
        global_dsp = operator_source.specialize_globals(
            global_library, params, device.get("automation", {}),
            neutral_unrouted_hosts=neutral_unrouted_hosts,
        )
        source = source.replace('library("operator_global.lib")', f"environment {{\n{global_dsp}\n}}")
        entry = "process = voice(freq,gain,gate);"
        if explicit:
            signature, voice = ("f,v,g,a,prev", "voiceGlide(f,v,g,prev)") if glide else ("f,v,g,a", "voice(f,v,g)")
            source = source.replace(entry, f"process({signature}) = {voice} : *(a),*(a);")
        elif device.get("mono_schedule") or glide:
            mono = device.get("mono_schedule")
            if entry not in source:
                raise ValueError(f"Operator DSP is missing its {'scheduled' if mono else 'polyphonic'} voice entry point")
            scheduled_voice = ("process(f,v,g) = voice(f,v,g);" if mono else
                               "process(previous) = voiceGlide(freq,gain,gate,previous);")
            source = source.replace(entry, scheduled_voice, 1)
        source = operator_source.specialize(source, params, device.get("automation", {}))
    if kind == "analog":
        proc.set_dsp_string(analog_source(dsp.read_text(), device))
        params.clear()
    elif specialize_source:
        proc.set_dsp_string(source)
    else:
        proc.set_dsp(str(dsp))
    descriptions = {p["label"]: p for p in proc.get_parameters_description()}
    for key, val in params.items():
        param = descriptions[key]
        if not param["min"] <= c_float(val).value <= param["max"]:
            raise ValueError(f"{name}/{key} = {val} outside DSP range")
        proc.set_parameter(param["index"], val)
    return proc
