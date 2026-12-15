"""Transform one track's (pitch, velocity, start beat, duration beats) notes."""
import math
from bisect import bisect_right
from heapq import heapify, heappop, heappush
from operator import itemgetter
from random import Random


PITCH_BEND = "opHostPitchBend"
# Each entry names Live's controller target, Operator route and optional Drift source.
CLIP_CONTROLLERS = {
    PITCH_BEND: (0, "Bend", None),
    "opHostChannelPressure": (1, "Pressure", 6),
    "opHostModWheel": (3, "Wheel", 5),
}

_onset = itemgetter(2)


class UnboundedNoteEcho(ValueError):
    """Note Echo generates repeats that require an explicit transport stop."""


def retrigger(notes, *, shared_releases=False):
    """Resolve attacks at the same pitch, optionally honoring every voice's note-off."""
    releases = {}
    if shared_releases:
        for pitch, _, start, duration, *_ in notes:
            releases.setdefault(pitch, []).append(start + duration)
        for times in releases.values():
            times.sort()

    output, previous = [], {}
    for note in notes:
        pitch, _, start, duration = note[:4]
        if (index := previous.get(pitch)) is not None:
            old_note = output[index]
            elapsed = start - old_note[2]
            if not elapsed:
                continue
            if old_note[2] + old_note[3] > start:
                output[index] = (*old_note[:3], elapsed, *old_note[4:])
        if shared_releases:
            times = releases[pitch]
            note = (*note[:3], min(duration, times[bisect_right(times, start)] - start), *note[4:])
        previous[pitch] = len(output)
        output.append(note)
    return output


def _arp_pattern(pitches, direction):
    if direction in ("up_down", "down_up", "up_and_down", "down_and_up"):
        if direction.startswith("down"):
            pitches.reverse()
        mirrored = (pitches[::-1] if direction in ("up_and_down", "down_and_up")
                    else pitches[-2:0:-1])
        return pitches + mirrored
    if direction.startswith(("pinky", "thumb")) and len(pitches) > 1:
        pinky = direction.startswith("pinky")
        anchor = pitches[-1] if pinky else pitches[0]
        moving = pitches[:-1] if pinky else pitches[1:]
        if direction.endswith("bounce"):
            moving += moving[-2:0:-1]
        pairs = ((pitch, anchor) if pinky else (anchor, pitch) for pitch in moving)
        return [pitch for pair in pairs for pitch in pair]
    if direction == "diverge":
        center = (len(pitches) - 1) / 2
        return [pitches[i] for i in sorted(range(len(pitches)), key=lambda i: abs(i - center))]
    if direction in ("converge", "converge_diverge"):
        outside_in = [pitches[i // 2] if i % 2 == 0 else pitches[-1 - i // 2]
                      for i in range(len(pitches))]
        return outside_in + outside_in[-2:0:-1] if direction == "converge_diverge" else outside_in
    return pitches


def _milliseconds_to_beats(milliseconds, tempo):
    return milliseconds * tempo / 60000


def _beat_length(device, tempo):
    return device["beats"] if "beats" in device else _milliseconds_to_beats(device["milliseconds"], tempo)


def _round_velocity(velocity):
    return int(velocity + 0.5)


def _note_echo(notes, device, tempo, stop):
    if "sixteenths" in device:
        delay = device["sixteenths"] * (1 + device["sync_offset"]) / 4
    else:
        milliseconds = device["milliseconds"]
        if not 1 <= milliseconds <= 2000:
            raise ValueError("invalid Note Echo time in milliseconds")
        delay = _milliseconds_to_beats(math.floor(milliseconds + 0.5), tempo)
    pitch_step, delay_gain, feedback, mute = itemgetter("pitch", "delay_gain", "feedback", "mute")(device)
    if not (math.isfinite(delay) and delay > 0 and pitch_step in range(-12, 13)
            and 0 <= delay_gain <= 1 and 0 <= feedback <= 1):
        raise ValueError("invalid Note Echo settings")
    feedback_gain = math.sqrt(feedback)
    unbounded = feedback == 1 and pitch_step == 0
    output = []
    last_attack = {}
    # Live ignores a second incoming attack while the source holds the same pitch.
    held_until = {}
    queue = []
    for index, (pitch, velocity, time, duration, *_) in enumerate(notes):
        if time < held_until.get(pitch, 0):
            continue
        held_until[pitch] = time + duration
        queue.append((round(time, 10), math.inf, index, pitch, int(velocity)))
    heapify(queue)
    while queue:
        time_key, priority, index, pitch, velocity = heappop(queue)
        repeat = 0 if priority == math.inf else priority
        source = notes[index]
        start, duration = source[2:4]
        # Prefer a first echo over feedback at a shared time and pitch.
        # A coincident dry attack can still seed its own delay.
        if last_attack.get(pitch) == time_key:
            if repeat:
                continue
        elif repeat or not mute:
            last_attack[pitch] = time_key
            output.append((pitch, velocity, start + repeat * delay, duration, 64, *source[5:]))
        next_velocity = int(velocity * feedback_gain) if repeat else _round_velocity(velocity * delay_gain)
        next_pitch = pitch + int(pitch_step)
        if not next_velocity or not 0 <= next_pitch <= 127:
            continue
        next_time = start + (repeat + 1) * delay
        if unbounded:
            if stop is None:
                raise UnboundedNoteEcho("Note Echo with 100% feedback and zero pitch shift requires --tail")
            if next_time >= stop:
                continue
        heappush(queue, (round(next_time, 10), repeat + 1, index, next_pitch, next_velocity))
    return retrigger(output)


def _arpeggiate(notes, device, tempo, end_beat):
    # Releases precede attacks at a shared boundary. Retrigger Off keeps the
    # clock aligned to the transport grid, including across a rest.
    notes = retrigger(notes)
    events = [event for i, (_, _, start, duration, *_) in enumerate(notes)
              for event in ((start, 1, i), (start + duration, 0, i))]
    hold = device.get("hold", False)
    if hold:
        if end_beat is None:
            raise ValueError("arpeggiator Hold requires an arrangement end")
        events = [event for event in events if event[0] < end_beat]
        events.append((end_beat, -1, 0))
    active = {}
    held = set()
    output = []
    step = _beat_length(device, tempo)
    direction = device["direction"]
    is_chord, is_random = direction == "chord", direction.startswith("random")
    use_clip_scale = device.get("use_current_scale")
    manual_scale = (device.get("transpose_scale"),)
    velocity_target = device.get("velocity_target")
    offset, steps = device.get("offset", 0), device.get("steps", 0)
    repeat_cycles = device.get("repeats", 0) * (steps + 1)
    follows_pitch = not (offset or steps)
    distance = device.get("distance", 0)
    decay_beats = _milliseconds_to_beats(device.get("velocity_decay_ms", 0), tempo)
    reset_beats = device.get("retrigger_beats")
    swing_unit = device.get("swing_beats", 0)
    swing_amount = device.get("swing_amount", 0)
    rng = Random(device.get("seed", 0))
    random_set, random_pool = (), []

    def tick_at(index):
        beat = index * step
        if swing_unit and swing_amount:
            units = beat / swing_unit
            nearest = round(units)
            if nearest % 2 and math.isclose(units, nearest, abs_tol=1e-9):
                beat += swing_unit * swing_amount / 3
        return beat

    if not math.isfinite(step) or step <= 0:
        raise ValueError("arpeggiator requires a positive finite beat division")
    for time, on, i in sorted(events):
        while active and tick < time:
            if reset_beats and math.floor((index * step + 1e-9) / reset_beats) > math.floor(
                    ((index - 1) * step + 1e-9) / reset_beats):
                last, position, slot_adjustment = None, 0, 0
            pitches = list(active) if direction == "played" else sorted(active, reverse=direction == "down")
            pitches = _arp_pattern(pitches, direction)
            pattern_length = 1 if is_chord else len(pitches)
            if (direction in ("converge", "diverge") and previous_count > len(active)
                    and last in pitches and follows_pitch):
                slot_adjustment = pitches.index(last) + 1 - position
            position_in_pattern = position if is_random else position + offset + slot_adjustment
            cycle, slot = divmod(position_in_pattern, pattern_length)
            if direction == "random":
                chosen = [rng.choice(pitches)]
            elif is_random:
                signature = tuple(pitches)
                if signature != random_set or (direction == "random_other" and slot == 0):
                    random_set = signature
                    random_pool = rng.sample(pitches, pattern_length)
                chosen = [random_pool[(slot + offset) % pattern_length]]
            elif is_chord:
                chosen = pitches
            else:
                # These styles follow the last pitch when the held keys change.
                if follows_pitch and direction == "played":
                    slot = (pitches.index(last) + 1) % pattern_length if last in active else 0
                elif follows_pitch and direction in ("up", "down"):
                    order = -1 if direction == "down" else 1
                    slot = next((i for i, p in enumerate(pitches)
                                 if last is not None and order * p > order * last), 0)
                last = pitches[slot]
                chosen = [last]
            shift = (cycle % (steps + 1)) * distance
            previous_count = len(active)
            next_tick = tick_at(index + 1)
            if not repeat_cycles or position < repeat_cycles * pattern_length:
                duration = (next_tick - tick) * device["gate"]
                for pitch in chosen:
                    voice = active[pitch]
                    scale = voice[5:] if use_clip_scale else manual_scale
                    output_pitch = _transpose(pitch, shift, scale)
                    if not 0 <= output_pitch <= 127:
                        continue
                    velocity = voice[1]
                    if velocity_target is not None:
                        origin = voice[2] if device["retrigger_velocity"] else pattern_start
                        fraction = min(1, max(0, (tick - origin) / decay_beats))
                        velocity = max(1, velocity + (velocity_target - velocity) * fraction)
                    output.append((output_pitch, velocity, tick, duration, *voice[4:]))
            position, index, tick = position + 1, index + 1, next_tick
        if on < 0:
            break
        note = notes[i]
        pitch = note[0]
        if not on:
            held.discard(pitch)
            if not hold:
                active.pop(pitch, None)
            continue
        if hold and not held:
            active.clear()
        if not active:
            index = math.floor(time / step)
            if tick_at(index) < time:
                index += 1
            tick, pattern_start, previous_count = tick_at(index), time, 0
        if not active or device.get("retrigger_note"):
            last, position, slot_adjustment = None, 0, 0
        if hold and pitch in active:
            del active[pitch]
        else:
            active[pitch] = note
        held.add(pitch)
    return retrigger(output)


def _transpose(pitch, shift, context):
    if not context or context[0] is None:
        return pitch + shift
    root, intervals = context[0]
    if not 0 <= root < 12 or not intervals or list(intervals) != sorted(set(intervals)):
        raise ValueError("invalid clip scale")
    if any(not 0 <= interval < 12 for interval in intervals):
        raise ValueError("invalid clip scale interval")
    octave, pc = divmod(pitch - root, 12)
    index = bisect_right(intervals, pc) - 1
    higher = intervals[index + 1] if index + 1 < len(intervals) else 12 + intervals[0]
    lower = intervals[index] - (12 if index < 0 else 0)
    if higher - pc < pc - lower:
        index += 1
    octave_delta, dest = divmod(index + shift, len(intervals))
    return root + 12 * (octave + octave_delta) + intervals[dest]


def _clamp_velocity(velocity):
    return min(127, max(1, velocity))


def _velocity(value, device, rng):
    low = device["lowest"]
    span = min(127 - low, device["range"])
    spread = device.get("random", 0)
    if device["mode"] == "fixed":
        value = device["high"]
    elif device["mode"] == "gate" and not low < value < low + span:
        return None
    else:
        if span:
            mapped = min(127, max(0, 127 * (value - low) / span))
        else:
            mapped = 63 if value == low else (127 if value > low else 0)

        def exponent(amount):
            return 1 / (1 + 3 * amount) if amount >= 0 else 1 - 3 * amount

        fraction = (mapped / 128) ** exponent(device.get("drive", 0))
        centered = 2 * fraction - 1
        shaped = math.copysign(abs(centered) ** exponent(device.get("compand", 0)), centered)
        mapped = _clamp_velocity(64 * (1 + shaped))
        low, high = device["low"], device["high"]
        value = low + mapped / 127 * (high - low)
    if spread:
        value += rng.uniform(-spread, spread)
    return _clamp_velocity(value)


def _transform_notes(notes, device, rng):
    """Transform pitches or velocities without moving the attacks."""
    kind, use_scale = device["type"], device.get("use_current_scale")
    lowest, operation = device.get("lowest", 0), device.get("operation", "attack")
    previous_pitch, cycle = None, 0
    output = []
    for pitch, velocity, start, duration, release, *context in notes:
        scale = context if use_scale else ()
        if kind == "pitch":
            highest = min(127, lowest + device.get("range", 127))
            mode = device.get("range_mode", "block")
            if mode == "block" and not lowest <= pitch <= highest:
                continue
            shift = device["degrees"] if use_scale else device["semitones"]
            pitch = _transpose(pitch, shift, scale)
            if mode == "fold":
                pitch = lowest + (pitch - lowest) % (highest - lowest + 1)
            elif mode == "limit":
                pitch = min(highest, max(lowest, pitch))
            pitch = min(127, max(0, pitch))
        elif kind == "random":
            alternate, sign, choices = device.get("alternate", True), device.get("sign", 0), device["choices"]
            period = 2 * choices if sign == 2 and alternate else choices
            cycle = (cycle + 1) % period if pitch == previous_pitch else 0
            previous_pitch = pitch
            offset = 0
            if rng.random() < device.get("chance", 1):
                offset = cycle % choices if alternate else rng.randint(1, choices)
                negative = cycle >= choices if alternate else sign == 2 and rng.randrange(2)
                if sign == 1 or negative:
                    offset = -offset
            pitch = _transpose(pitch, offset * device["interval"], scale)
        elif kind == "scale":
            if lowest <= pitch < lowest + device.get("range", 128):
                if use_scale:
                    pitch = _transpose(pitch, device.get("transpose", 0), scale)
                else:
                    pc = (pitch - device["base"]) % 12
                    mapped = device["mapping"][pc]
                    if mapped == -1:
                        continue
                    shift = mapped - pc
                    if device.get("fold") and abs(shift) > 6:
                        shift -= 12 if shift > 0 else -12
                    pitch += shift + device.get("transpose", 0)
        elif kind == "velocity":
            if operation != "release":
                velocity = _velocity(velocity, device, rng)
                if velocity is None:
                    continue
            if operation != "attack":
                changed_release = _velocity(release, device, rng)
                release = changed_release if changed_release is not None else 0
        else:
            raise ValueError(f"unknown MIDI effect {kind}")
        if 0 <= pitch <= 127:
            output.append((pitch, velocity, start, duration, release, *context))
    return retrigger(output) if kind in ("scale", "random") else output


def _chord_notes(notes, device, tempo, rng):
    output = []
    use_scale = device.get("use_current_scale")
    for pitch, velocity, start, duration, *metadata in notes:
        scale = metadata[1:] if use_scale else ()
        root = _transpose(pitch, 0, scale)
        chord = {root: velocity}
        for shift, gain, *probability in device["voices"]:
            shifted_pitch = _transpose(root, shift, scale)
            if shifted_pitch in chord or not 0 <= shifted_pitch <= 127:
                continue
            if probability and rng.random() >= probability[0]:
                continue
            chord[shifted_pitch] = _clamp_velocity(velocity * gain)
        strum = _milliseconds_to_beats(device.get("strum_ms", 0), tempo)
        voices = reversed(chord.items()) if strum < 0 else chord.items()
        spacing = abs(strum)
        steps, tension, crescendo = len(chord) - 1, device.get("tension", 0), device.get("crescendo", 0)
        for index, (voice_pitch, voice_velocity) in enumerate(voices):
            delay = index * spacing
            if steps and spacing:
                fraction = index / steps
                if tension:
                    power = 1 + 2 * tension**2
                    progress = 1 - (1 - fraction)**power if tension > 0 else fraction**power
                    delay = steps * spacing * progress
                if crescendo:
                    gain = 1 + crescendo * fraction - max(0, crescendo)
                    voice_velocity = max(1, voice_velocity * gain)
            if delay < duration:
                voice_start, voice_duration = start + delay, duration - delay
                # A positive remainder can round the release back to the attack beat.
                if voice_start + voice_duration == voice_start:
                    continue
                output.append((voice_pitch, voice_velocity, voice_start, voice_duration, *metadata))
    return retrigger(sorted(output, key=_onset), shared_releases=True)


def _note_length(notes, device, tempo, end_beat):
    output = []
    latch = device.get("latch")
    length = _beat_length(device, tempo) * device["gate"] if notes else 0
    for pitch, velocity, start, duration, release, *context in notes:
        if device.get("note_off"):
            start += duration
            balance, decay_ms = device["balance"], device["decay_ms"]
            # At maximum decay time Live preserves attack velocity throughout the note.
            key_factor = 1 + (64 - pitch) * device["key_scale"] / 64
            decay_units = duration * 60000 / (tempo * decay_ms)
            decay = math.exp(-9.672 * key_factor * decay_units) if decay_ms < 60000 else 1
            velocity = max(1, velocity * (1 - balance) * decay + release * balance)
        if (length != 0 or latch) and 0 <= pitch <= 127:
            output.append((pitch, velocity, start, length, release, *context))
    if latch:
        if end_beat is None:
            raise ValueError("Note Length Latch requires an arrangement end")
        # A new group begins when no source note is held. Its first generated
        # attack releases the previous group, even when triggered on note-off.
        groups, held_until = [], -math.inf
        for source, generated in zip(notes, output):
            start, duration = source[2:4]
            if start >= held_until:
                groups.append([])
            held_until = max(held_until, start + duration)
            groups[-1].append(generated)
        starts = [min(map(_onset, group)) for group in groups]
        output = [(*note[:3], stop - note[2], *note[4:])
                  for group, stop in zip(groups, (*starts[1:], end_beat))
                  for note in group if note[2] < stop]
    return retrigger(sorted(output, key=_onset))


def apply_midi(notes, devices, tempo, *, quantize_velocity=True, include_release_velocity=False,
               end_beat=None, echo_end_beat=None, keep_context=False, include_expression=False):
    """Process one track. Round once for MIDI 1 scheduling; use raw values for Live comparisons."""
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError("MIDI tempo must be finite and positive")
    for stop, label in ((end_beat, "MIDI arrangement end"), (echo_end_beat, "Note Echo stop")):
        if stop is not None and (not math.isfinite(stop) or stop < 0):
            raise ValueError(f"{label} must be finite and nonnegative")
    notes = sorted((tuple(note) if len(note) >= 5 else (*note, 64) for note in notes), key=_onset)
    for pitch, velocity, start, duration, release, *_ in notes:
        if not (0 <= pitch <= 127 and 1 <= velocity <= 127 and math.isfinite(start) and start >= 0
                and 0 <= release <= 127 and math.isfinite(start + duration) and start + duration > start):
            raise ValueError(f"invalid MIDI note {(pitch, velocity, start, duration)}")
    for device in devices:
        if not device.get("enabled", True):
            continue
        kind = device["type"]
        if kind == "arpeggiator":
            notes = _arpeggiate(notes, device, tempo, end_beat)
        elif kind == "note_echo":
            notes = _note_echo(notes, device, tempo, echo_end_beat)
        else:
            rng = Random(device.get("seed", 0))
            if kind == "note_length":
                notes = _note_length(notes, device, tempo, end_beat)
            elif kind == "chord":
                notes = _chord_notes(notes, device, tempo, rng)
            else:
                notes = _transform_notes(notes, device, rng)
    if echo_end_beat is not None:
        notes = [(*note[:3], min(note[3], echo_end_beat - note[2]), *note[4:])
                 for note in notes if note[2] < echo_end_beat]
    if keep_context:
        return notes
    fields = 7 if include_expression else 5 if include_release_velocity else 4
    if quantize_velocity:
        return [(p, _round_velocity(v), t, length, _round_velocity(release), *context)[:fields]
                for p, v, t, length, release, *context in notes]
    return [note[:fields] for note in notes]
