"""Transform one track's (pitch, velocity, start beat, duration beats) notes."""
import math
from bisect import bisect_right
from functools import partial
from heapq import heapify, heappop, heappush
from operator import itemgetter
from random import Random

from .midi_controls import clocked, settings_at
from .parameters import envelope_value
from .zones import route


_onset = itemgetter(2)
attack_order = partial(sorted, key=_onset)


def midi_hz(key):
    return 440 * 2**((key-69)/12)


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


def _synced(device):
    return device.get("sync", "beats" in device)


def _beat_length(device, tempo):
    if _synced(device):
        return device["beats"]
    return _milliseconds_to_beats(device["milliseconds"], tempo)


def _gate_changes(device):
    return sorted({time for key, lane in device.get("automation", {}).items()
                   if key in ("gate", "sync", "rate_index", "milliseconds")
                   for time, *_ in lane})


def _gate_length(device, controls, start, tempo, changes, interval=None):
    # Note Length and Arpeggiator compare elapsed time with the current
    # deadline. A reduction past the playhead closes the gate immediately.
    length = (interval or _beat_length(controls, tempo)) * controls["gate"]
    i = bisect_right(changes, start)
    while i < len(changes) and changes[i] < start + length:
        time = changes[i]
        current = settings_at(device, time)
        length = _beat_length(current, tempo) * current["gate"]
        if length <= time-start:
            return time-start
        i += 1
    return length


def _round_velocity(velocity):
    return int(velocity + 0.5)


def _echo_delay(device, tempo):
    if device.get("sync", "sixteenths" in device):
        delay = device["sixteenths"] * (1 + device["sync_offset"]) / 4
    else:
        milliseconds = device["milliseconds"]
        if not 1 <= milliseconds <= 2000:
            raise ValueError("invalid Note Echo time in milliseconds")
        delay = _milliseconds_to_beats(math.floor(milliseconds + 0.5), tempo)
    pitch_step, delay_gain, feedback = itemgetter("pitch", "delay_gain", "feedback")(device)
    if not (math.isfinite(delay) and delay > 0 and pitch_step in range(-12, 13)
            and 0 <= delay_gain <= 1 and 0 <= feedback <= 1):
        raise ValueError("invalid Note Echo settings")
    return delay


def _note_echo(notes, device, tempo, stop):
    lanes = device.get("automation", {})
    settled = max((points[-1][0] for key, points in lanes.items()
                   if key in ("active", "feedback", "pitch")), default=0)
    moving_delay = any(any(p[1] != points[0][1] for p in points)
                       for key, points in lanes.items() if key in ("sync", "milliseconds", "sync_offset", "division"))
    output = []
    last_attack = {}
    # Live ignores a second incoming attack while the source holds the same pitch.
    held_until = {}
    queue = []
    for index, (pitch, velocity, time, duration, *_) in enumerate(notes):
        if time < held_until.get(pitch, 0):
            continue
        held_until[pitch] = time + duration
        queue.append((round(time, 10), math.inf, index, pitch, int(velocity), time))
    heapify(queue)
    while queue:
        time_key, priority, index, pitch, velocity, time = heappop(queue)
        controls = settings_at(device, time)
        if not controls.get("active", True):
            continue
        delay = _echo_delay(controls, tempo)
        repeat = 0 if priority == math.inf else priority
        source = notes[index]
        start, duration = source[2:4]
        # Prefer a first echo over feedback at a shared time and pitch.
        # A coincident dry attack can still seed its own delay.
        if last_attack.get(pitch) == time_key:
            if repeat:
                continue
        elif repeat or not controls["mute"]:
            last_attack[pitch] = time_key
            output.append((pitch, velocity, time, duration, 64, *source[5:]))
        next_velocity = (int(velocity * math.sqrt(controls["feedback"])) if repeat else
                         _round_velocity(velocity * controls["delay_gain"]))
        next_time = time + delay if moving_delay else start + (repeat + 1) * delay
        # The transposer follows the delay line, inside the feedback loop.
        next_pitch = pitch + int(settings_at(device, next_time)["pitch"])
        if not next_velocity or not 0 <= next_pitch <= 127:
            continue
        if next_time <= time:
            raise ValueError("Note Echo interval is too short for the timeline")
        if stop is not None and next_time >= stop:
            continue
        if stop is None and controls["feedback"] == 1 and not controls["pitch"] and time >= settled:
            raise UnboundedNoteEcho("Note Echo with 100% feedback and zero pitch shift requires --tail")
        heappush(queue, (round(next_time, 10), repeat + 1, index, next_pitch, next_velocity, next_time))
    return retrigger(output)


def _arpeggiate(notes, device, tempo, end_beat, rate):
    # Releases precede attacks at a shared boundary. Retrigger Off keeps the
    # clock aligned to the transport grid, including across a rest.
    notes = retrigger(notes)
    events = [event for i, (_, _, start, duration, *_) in enumerate(notes)
              for event in ((start, 1, i), (start + duration, 0, i))]
    lanes = device.get("automation", {})
    # Hold releases and bypass boundaries can occur between two incoming notes.
    clock, bypass, release_hold, stop = -4, -3, -2, -1
    changes = _gate_changes(device)
    for key in ("sync", "rate_index", "milliseconds"):
        events.extend((beat, clock, 0) for beat, *_ in lanes.get(key, ()))
    for key, action in (("hold", release_hold), ("active", bypass)):
        events.extend((beat, action, 0) for beat, value, *_ in lanes.get(key, ()) if not value)
    if device.get("hold") or "hold" in lanes:
        if end_beat is None:
            raise ValueError("arpeggiator Hold requires an arrangement end")
        events = [event for event in events if event[0] < end_beat]
        events.append((end_beat, stop, 0))
    active = {}
    held = set()
    output = []
    swing_amount = device.get("swing_amount", 0)
    rng = Random(device.get("seed", 0))
    random_set, random_pool = (), []

    def swing(beat, settings):
        unit = settings.get("swing_beats", 0)
        if unit and swing_amount:
            # Stretch the first half of each pair and compress the second.
            # Subdivisions follow the same grid, so fast notes stay ordered.
            phase = beat % (2*unit)
            beat += min(phase, 2*unit - phase) * swing_amount / 3
        return beat

    def interval(settings):
        step = _beat_length(settings, tempo)
        if not math.isfinite(step) or step <= 0:
            raise ValueError("arpeggiator requires a positive finite beat division")
        if not _synced(settings):
            # Count completed sample intervals from a shared origin to
            # avoid accumulating beat-rounding errors over long runs.
            frames_per_beat = rate * 60 / tempo
            step = math.ceil(step * frames_per_beat - 1e-9) / frames_per_beat
        return step

    def first_tick(time, settings, step):
        if not _synced(settings):
            return time, 0
        index = math.floor(time / step)
        while index and swing((index-1) * step, settings) >= time:
            index -= 1
        if swing(index * step, settings) < time:
            index += 1
        return 0, index

    events.sort()
    last_step = 0
    for event_index, (time, on, i) in enumerate(events):
        while active and tick < time:
            controls = settings_at(device, tick)
            direction = controls["direction"]
            is_chord, is_random = direction == "chord", direction.startswith("random")
            offset, steps = controls.get("offset", 0), controls.get("steps", 0)
            follows_pitch = not (offset or steps)
            repeat_cycles = controls.get("repeats", 0) * (steps + 1)
            reset_beats = controls.get("retrigger_beats")
            if reset_beats and math.floor((grid + 1e-9) / reset_beats) > math.floor(
                    (previous_grid + 1e-9) / reset_beats):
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
            shift = (cycle % (steps + 1)) * controls.get("distance", 0)
            previous_count = len(active)
            previous_grid = grid
            # A groove switch can move the next subdivision into the past.
            while True:
                index += 1
                grid = origin + index * step
                if grid <= previous_grid:
                    raise ValueError("arpeggiator interval is too short for the timeline")
                next_tick = swing(grid, controls)
                if next_tick > tick:
                    break
            if not repeat_cycles or position < repeat_cycles * pattern_length:
                last_step = len(output)
                duration = _gate_length(device, controls, tick, tempo, changes, next_tick-tick)
                for pitch in chosen:
                    voice = active[pitch]
                    scale = voice[5:] if controls.get("use_current_scale") else (controls.get("transpose_scale"),)
                    output_pitch = _transpose(pitch, shift, scale)
                    if not 0 <= output_pitch <= 127:
                        continue
                    velocity = voice[1]
                    velocity_target = controls.get("velocity_target")
                    if controls.get("velocity_on", velocity_target is not None):
                        decay_beats = _milliseconds_to_beats(controls["velocity_decay_ms"], tempo)
                        attack = voice[2] if controls["retrigger_velocity"] else pattern_start
                        fraction = min(1, max(0, (tick - attack) / decay_beats))
                        velocity = max(1, velocity + (velocity_target - velocity) * fraction)
                    output.append((output_pitch, velocity, tick, duration, 64, *voice[5:]))
            position, tick = position + 1, next_tick
        if on == clock:
            if active:
                current = settings_at(device, time)
                new_step = interval(current)
                if new_step != step or _synced(current) != synced:
                    step, synced = new_step, _synced(current)
                    if synced:
                        origin, index = first_tick(time, current, step)
                        grid = index * step
                        tick = swing(grid, current)
                    else:
                        # A faster clock can advance a pending tick, but a
                        # slower one takes effect only after that tick.
                        origin = grid = tick = min(tick, time + step)
                        index = 0
            continue
        if on == bypass:
            active.clear()
            held.clear()
            continue
        if on == release_hold:
            active = {p: n for p, n in active.items() if p in held}
            continue
        if on == stop:
            break
        controls = settings_at(device, time)
        hold = controls.get("hold", False)
        note = notes[i]
        pitch = note[0]
        if not on:
            held.discard(pitch)
            if not hold:
                active.pop(pitch, None)
                # Stopping on a clock boundary closes the last step's
                # overlapping gates. Short off-grid inputs keep a full gate.
                last_event = event_index+1 == len(events) or events[event_index+1][0] > time
                if not active and last_event and tick == time:
                    for j in range(last_step, len(output)):
                        note = output[j]
                        if note[2] + note[3] > time:
                            output[j] = (*note[:3], time-note[2], *note[4:])
            continue
        if hold and not held:
            active.clear()
        if not active:
            synced, step = _synced(controls), interval(controls)
            origin, index = first_tick(time, controls, step)
            grid, previous_grid = origin + index*step, origin + (index-1)*step
            tick, pattern_start, previous_count = swing(grid, controls), time, 0
        if not active or controls.get("retrigger_note"):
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


def _transform_notes(notes, patch, rng):
    """Transform pitches or velocities without moving the attacks."""
    kind = patch["type"]
    previous_pitch, cycle = None, 0
    output = []
    for pitch, velocity, start, duration, release, *context in notes:
        device = settings_at(patch, start)
        lowest = device.get("lowest", 0)
        use_scale = device.get("use_current_scale")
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
                    mapped = device.get(f"mapping.{pc}", device["mapping"][pc])
                    if mapped == -1:
                        continue
                    shift = mapped - pc
                    if device.get("fold") and abs(shift) > 6:
                        shift -= 12 if shift > 0 else -12
                    pitch += shift + device.get("transpose", 0)
        elif kind == "velocity":
            if device.get("operation") != "release":
                velocity = _velocity(velocity, device, rng)
                if velocity is None:
                    continue
            device = settings_at(patch, start + duration)
            if device.get("active", True) and device.get("operation", "attack") != "attack":
                changed_release = _velocity(release, device, rng)
                release = changed_release if changed_release is not None else 0
        else:
            raise ValueError(f"unknown MIDI effect {kind}")
        if 0 <= pitch <= 127:
            output.append((pitch, velocity, start, duration, release, *context))
    return retrigger(output) if kind in ("scale", "random") else output


def _chord_notes(notes, patch, tempo, rng):
    output = []
    for pitch, velocity, start, duration, *metadata in notes:
        device = settings_at(patch, start)
        use_scale = device.get("use_current_scale")
        scale = metadata[1:] if use_scale else ()
        root = _transpose(pitch, 0, scale)
        chord = {root: velocity}
        for i, (shift, gain, *probability) in enumerate(device["voices"], 1):
            if use_scale and "scale_shifts" in device:
                shift = device["scale_shifts"][i-1]
            shift = device.get(f"degrees.{i}" if use_scale else f"shift.{i}", shift)
            gain = device.get(f"gain.{i}", gain)
            chance = device.get(f"chance.{i}", probability[0] if probability else 1)
            shifted_pitch = _transpose(root, shift, scale)
            if shifted_pitch in chord or not 0 <= shifted_pitch <= 127:
                continue
            if chance != 1 and rng.random() >= chance:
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
    return retrigger(attack_order(output), shared_releases=True)


def _note_length(notes, patch, tempo, end_beat):
    output = []
    groups, held_until = [], -math.inf
    changes = _gate_changes(patch)
    lanes = patch.get("automation", {})
    stops = sorted(time for key in ("latch", "active")
                   for time, enabled, *_ in lanes.get(key, ()) if not enabled)
    for pitch, velocity, start, duration, release, *context in notes:
        # The first attack in a new source group releases the previous latch.
        if start >= held_until:
            groups.append([])
        held_until = max(held_until, start + duration)
        device = settings_at(patch, start)
        if device.get("note_off"):
            start += duration
            device = settings_at(patch, start)
            if not device.get("active", True):
                continue
            balance, decay_ms = device["balance"], device["decay_ms"]
            # At maximum decay time Live preserves attack velocity throughout the note.
            key_factor = 1 + (64 - pitch) * device["key_scale"] / 64
            decay_units = duration * 60000 / (tempo * decay_ms)
            decay = math.exp(-9.672 * key_factor * decay_units) if decay_ms < 60000 else 1
            velocity = max(1, velocity * (1 - balance) * decay + release * balance)
        length = _gate_length(patch, device, start, tempo, changes)
        if device.get("latch"):
            if end_beat is None:
                raise ValueError("Note Length Latch requires an arrangement end")
            length = None
        if length != 0 and 0 <= pitch <= 127:
            groups[-1].append((pitch, velocity, start, length, 64, *context))
    groups = [group for group in groups if group]
    starts = [min(map(_onset, group)) for group in groups]
    for group, next_group in zip(groups, (*starts[1:], end_beat)):
        for note in group:
            if note[3] is None:
                stop = next_group
                edge = bisect_right(stops, note[2])
                if edge < len(stops):
                    stop = min(stop, stops[edge])
                if stop <= note[2]:
                    continue
                note = (*note[:3], stop - note[2], *note[4:])
            output.append(note)
    return retrigger(attack_order(output))


def post_fx(track, notes, tempo, end_beat, echo_end=None, *, rate=48000):
    """Keep scale and release metadata until the final chain's MIDI effects."""
    return apply_midi(notes, track["midi"], tempo, rate=rate, end_beat=end_beat,
                      echo_end_beat=echo_end, keep_context=True)


def apply_midi(notes, devices, tempo, *, rate=48000, quantize_velocity=True, include_release_velocity=False,
               end_beat=None, echo_end_beat=None, keep_context=False, include_expression=False):
    """Process one track. Round once for MIDI 1 scheduling; use raw values for Live comparisons."""
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError("MIDI tempo must be finite and positive")
    for stop, label in ((end_beat, "MIDI arrangement end"), (echo_end_beat, "Note Echo stop")):
        if stop is not None and (not math.isfinite(stop) or stop < 0):
            raise ValueError(f"{label} must be finite and nonnegative")
    notes = attack_order(tuple(note) if len(note) >= 5 else (*note, 64) for note in notes)
    for pitch, velocity, start, duration, release, *_ in notes:
        if not (0 <= pitch <= 127 and 1 <= velocity <= 127 and math.isfinite(start) and start >= 0
                and 0 <= release <= 127 and math.isfinite(start + duration) and start + duration > start):
            raise ValueError(f"invalid MIDI note {(pitch, velocity, start, duration)}")
    for device in devices:
        if not device.get("enabled", True):
            continue
        device = clocked(device, tempo, rate)
        kind = device["type"]
        # A bypassed attack keeps its original release even if the device switches on later.
        dry = []
        if switches := device.get("automation", {}).get("active"):
            wet = []
            for note in notes:
                (wet if envelope_value(switches, note[2], stepped=True) else dry).append(note)
            notes = wet
        if kind == "midi_rack":
            events = []
            for chain in device["chains"]:
                selected = route(device, chain, notes)
                if selected:
                    events.extend(post_fx(chain, selected, tempo, end_beat, echo_end_beat, rate=rate))
            notes = retrigger(attack_order(events)) if len(device["chains"]) > 1 else events
        elif kind == "arpeggiator":
            notes = _arpeggiate(notes, device, tempo, end_beat, rate)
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
        if dry:
            notes = attack_order(notes + dry)
    if echo_end_beat is not None:
        notes = [(*note[:3], min(note[3], echo_end_beat - note[2]), *note[4:])
                 for note in notes if note[2] < echo_end_beat]
    if keep_context:
        return notes
    return format_notes(notes, include_expression, include_release_velocity, quantize_velocity)


def format_notes(notes, include_expression=False, include_release_velocity=False, quantize_velocity=True):
    fields = 7 if include_expression else 5 if include_release_velocity else 4
    if quantize_velocity:
        return [(p, _round_velocity(v), t, length, _round_velocity(release), *context)[:fields]
                for p, v, t, length, release, *context in notes]
    return [note[:fields] for note in notes]
