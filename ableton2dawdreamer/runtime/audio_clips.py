"""Render portable Arrangement audio before the track's first insert."""

from dataclasses import dataclass
from functools import cache
from itertools import pairwise
import math

import numpy as np
import soundfile as sf

from . import TIME_TICKS
from .instruments import piecewise
from .automation import sample_lane, send_db, smooth_lane, split_loops


def load_sample(path):
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError(f"{path}: expected finite mono or stereo audio")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return audio.T, source_rate


def read_frames(audio, start, frames):
    """Read the source with silence on either side of the file."""
    first, last = max(0, start), min(audio.shape[1], start + frames)
    result = np.zeros((2, frames), dtype=np.float32)
    if first < last:
        result[:, first-start:last-start] = audio[:, first:last]
    return result


def halfband_downsample(audio):
    """Combine alternating samples through two banks of first-order allpasses."""
    from scipy.signal import sosfilt

    def cascade(samples, coefficients):
        sections = [[c, 1, 0, 1, c, 0] for c in coefficients]
        return sosfilt(np.asarray(sections, dtype=np.float32), samples)

    even = cascade(audio[:, ::2], (.07711508, .48207063, .79682047, .94125143))
    odd = cascade(audio[:, 1::2], (.26596853, .66510415, .88410151, .98200541))
    even[:, 1:] += odd[:, :-1]
    return even * .5


# Hi-Q uses a 16-sample Kaiser-windowed sinc. Each trim picks its own phase.
SINC_GRID = np.linspace(-8, 8, 4097)
SINC = .95 * np.sinc(.95 * SINC_GRID) * np.kaiser(len(SINC_GRID), 5 * np.pi)
# Hi-Q switches to a double-rate read at 9 source frames per 8 output
# frames. Only the fixed sample-rate converter stays single-rate at equality.
HALFBAND_THRESHOLD = 9 / 8
SEMITONE = np.float32(2 ** (1 / 12))
PHASE_UNIT = 1 << 32


def resample(audio, source_rate, rate, offset, frames, speed=1):
    """Read Hi-Q audio starting at a fractional output-frame offset."""
    if speed != 1:
        scale = source_rate / rate
        return pitched_read(audio, offset * scale, speed * scale, frames)
    if source_rate == rate:
        return read_frames(audio, math.floor(offset), frames)
    from scipy.signal import upfirdn

    # Large reductions interpolate at twice the destination rate before
    # decimation. The allpass state starts fresh at each clip boundary.
    factor = 2 if source_rate > HALFBAND_THRESHOLD * rate else 1
    divisor = math.gcd(source_rate, rate * factor)
    up, down = rate * factor // divisor, source_rate // divisor
    silence = max(0, math.ceil(-offset))
    if silence >= frames:
        return np.zeros((2, frames), dtype=np.float32)
    origin = (offset + silence) * source_rate / rate
    first = math.floor(origin)
    count = (frames - silence) * factor
    times = np.arange(-8*up, 8*up+1) / up + (origin - first)
    taps = np.interp(times, SINC_GRID, SINC, left=0, right=0).astype(np.float32)
    left = max(0, first - 8)
    right = first + math.ceil(count * down / up) + 8
    # Align the first requested sample with a decimation phase.
    delay = (first - left + 8) * up
    taps = np.pad(taps, (-delay % down, 0))
    skip = math.ceil(delay / down)
    data = upfirdn(taps, audio[:, left:right], up, down, mode="edge")[:, skip:skip+count]
    if factor == 2:
        data = halfband_downsample(data)
    return np.pad(data, ((0, 0), (silence, 0))) if silence else data


def pitched_read(audio, start, step, frames):
    """Sample the source along a constant-speed forward or reverse read head."""
    # Pre-filter very large reductions before the normal Hi-Q interpolation.
    if step < -2.5:
        return pitched_read(audio[:, ::-1], audio.shape[1]-1-start, -step, frames)
    if step > 2.5:
        from scipy.signal import resample_poly
        down = math.ceil(step / 2.5)
        # Align to the decimation grid and keep only the filter context.
        left = max(0, math.floor(start / down) - 24) * down
        right = (math.ceil((start + frames * step) / down) + 24) * down
        if right <= left or left >= audio.shape[1]:
            return np.zeros((2, frames), dtype=np.float32)
        audio = resample_poly(audio[:, left:right], 1, down, axis=1)
        start, step = (start - left) / down, step / down
    # Live's reverse grain reads directly through the interpolator. Only
    # the forward pass incurs the halfband filter's group delay.
    factor = 2 if step >= HALFBAND_THRESHOLD else 1
    result = np.zeros((2, frames * factor), dtype=np.float32)
    taps = np.arange(-7, 9)
    # Bound the workspace for long clips. Pitch steps need arbitrary phases,
    # unlike the small repeating set of phases for sample-rate conversion.
    for begin in range(0, result.shape[1], 16384):
        end = min(begin + 16384, result.shape[1])
        pos = start + np.arange(begin, end) * (step / factor)
        index = np.floor(pos).astype(np.int64)
        weights = np.interp((pos - index)[:, None] - taps, SINC_GRID, SINC)
        samples = audio[:, np.clip(index[:, None] + taps, 0, audio.shape[1] - 1)]
        block = np.einsum("cij,ij->ci", samples, weights)
        block[:, (pos < 0) | (pos >= audio.shape[1])] = 0
        result[:, begin:end] = block
    return halfband_downsample(result) if factor == 2 else result


def local_frames(settings, elapsed, frames_per_beat):
    """Map elapsed frames to the local clock of a clip or an independent envelope."""
    positions = np.asarray(elapsed + settings["offset"] * frames_per_beat)
    end = settings["loop_end"] * frames_per_beat
    if not settings["loop"]:
        return np.minimum(positions, end)
    start = settings["loop_start"] * frames_per_beat
    span = end - start
    if span <= 0:
        raise ValueError("expected an increasing Arrangement loop range")
    after = positions >= end - 1e-8
    wrapped = np.remainder(np.maximum(0, positions[after] - end), span)
    positions[after] = start + np.where(wrapped < span - 1e-8, wrapped, 0)
    return positions


def attacks(audio, rate):
    """Estimate Beats slice starts from rises in short-window stereo power."""
    from scipy.signal import find_peaks
    hop = max(1, round(.0025 * rate))
    # Compare the next 10 ms with the preceding 10 ms, including silence
    # before the file so a hit on the first sample can be detected.
    power = np.einsum("ij,ij->j", audio, audio)
    power = np.add.reduceat(power, np.arange(0, len(power), hop)) / (2 * hop)
    energy = np.convolve(np.pad(power, (5, 4)), np.ones(4), mode="valid") + 1e-10
    rise = energy[4:] / energy[:-4]
    peaks, _ = find_peaks(rise, height=3, distance=max(1, round(.04 * rate / hop)))
    # Refine the coarse energy crossing to the first sample of the attack.
    edges = []
    for peak in peaks:
        left = max(0, (peak - 2) * hop)
        window = np.max(np.abs(audio[:, left:left + 5 * hop]), axis=0)
        # Cut just before the rise. After silence, include the soft leading
        # edge so the threshold doesn't delay a drum with a ramped attack.
        threshold = .001 if window[0] == 0 else .05
        edge = left + np.argmax(window > threshold * window.max())
        # The earliest analysis point is the boundary after sample zero.
        edges.append(min(audio.shape[1] - 1, max(1, edge - 1)))
    return np.array(edges, dtype=float)


@dataclass
class WarpMap:
    points: np.ndarray  # source frames
    grid: np.ndarray    # output frames
    levels: np.ndarray
    tape_speeds: np.ndarray | None = None
    fixed: bool = False
    seek: float | None = None
    pickup: float = 0


def warp_map(clip, hits, source_rate, frames_per_beat, first, last, file_length, rate):
    """Locate source and destination frames for each read head, including groove timing."""
    beats, seconds = np.asarray(clip["warp_markers"], dtype=float).T
    sources = seconds * source_rate
    mode = clip.get("warp_mode", "beats")
    groove = clip.get("groove")
    granular = mode in ("tones", "texture")
    if granular and not groove:
        return WarpMap(sources, beats * frames_per_beat, np.ones(len(beats)))
    attacks = piecewise(hits, sources, beats)

    if groove:
        # Quantization moves source anchors before groove timing bends the grid.
        divisions = groove["divisions"]
        offsets, db = np.asarray(groove["steps"]).T
        slots = np.arange(len(offsets))

        def swing(t):
            return t + np.interp(t * divisions, slots, offsets, period=len(slots))

        if groove["quantize"] and len(hits):
            attacks += groove["quantize"] * (np.floor(attacks * divisions + .5) / divisions - attacks)
            keep = np.r_[np.diff(attacks) > 0, True]
            hits, attacks = hits[keep], attacks[keep]
            if len(hits) > 1:
                beats, sources = attacks, hits
        accents = 10 ** (np.interp(attacks * divisions, slots, db, period=len(slots)) / 20)
    else:
        accents = np.ones(len(hits))

    def subdivision_levels(times):
        # A subdivision inherits the last attack's accent.
        if not groove or not len(hits):
            return np.ones(len(times))
        return accents[np.maximum(0, attacks.searchsorted(times) - 1)]

    begin, end = first / frames_per_beat, last / frames_per_beat
    if mode != "beats" and groove:
        knots = np.arange(math.floor(begin * divisions) - 2, math.ceil(end * divisions) + 3) / divisions
        moved = swing(knots)
        # A large global amount can move a division past its neighbor.
        # Keep the later attack when two quantized events collide.
        keep = np.r_[np.diff(np.minimum.accumulate(moved[::-1])[::-1]) > 0, True]
        knots, moved = knots[keep], moved[keep]
        if granular:
            local = np.unique(np.concatenate((knots, beats, attacks)))
            grid = piecewise(local, knots, moved)
            return WarpMap(piecewise(local, beats, sources), grid * frames_per_beat,
                           subdivision_levels(np.nextafter(local, np.inf)))
    if mode == "repitch":
        # Re-Pitch repositions on eighth-beat ticks. Swing moves the read
        # position at each tick while the underlying marker slope sets pitch.
        grid = np.arange(begin, end, .125)
        local = np.interp(grid, moved, knots) if groove else grid
        points = piecewise(local, beats, sources)
        speeds = np.diff(sources) / (np.diff(beats) * frames_per_beat)
        speeds = speeds[np.searchsorted(beats[1:-1], local + 1e-10)]
        levels = subdivision_levels(grid + .125)
        # Coalesce a continuous trajectory into a single resampled read.
        changes = abs(np.diff(points) - speeds[:-1] * frames_per_beat / 8) > 1e-6
        keep = np.r_[True, changes | (abs(np.diff(speeds)) > 1e-10) | (np.diff(levels) != 0)]
        return WarpMap(points[keep], grid[keep] * frames_per_beat, levels[keep], speeds[keep])

    division = clip.get("preserve")
    fixed = bool(division) or not len(hits)
    if fixed:
        # With every transient deleted, Live falls back to half notes.
        step = division or 2
        grid = np.arange(math.floor(begin / step), math.ceil(end / step) + 2) * step
        points = piecewise(grid, beats, sources)
        levels = subdivision_levels(grid + step / 2)
    else:
        # Keep the slice under a trim and the following attack's pre-roll.
        left = max(0, attacks.searchsorted(begin, side="right") - 1)
        right = attacks.searchsorted(end) + 2
        grid, points = attacks[left:right].copy(), hits[left:right].copy()
        levels = accents[left:right]
        if grid[-1] < end or len(grid) == 1:
            boundary = piecewise(file_length, sources, beats)
            grid = np.r_[grid, boundary]
            points = np.r_[points, file_length]

    # Compressed slices seek to the mapped position. Stretched slices
    # resume at the pitched read head, possibly inside a repeat.
    seek = None
    pickup = 0
    if not fixed or (division and grid[0] < begin and not groove):
        origin = piecewise(begin, beats, sources)
        speed = 2 ** (clip.get("transpose", 0) / 12) * source_rate / rate
        projected = points[0] + (begin - grid[0]) * frames_per_beat * speed
        if fixed:
            seek = origin if projected < origin else None
        elif grid[0] > begin and max(abs(projected - origin), points[0] - origin) >= .002 * source_rate:
            grid, points = np.r_[begin, grid], np.r_[origin, points]
            levels = np.r_[levels[0], levels]
        else:
            continuing = grid[0] < begin and projected > origin
            if not (continuing and groove):
                # Merge a nearby attack but keep its clock for the first turn.
                seek = projected if continuing else None
                pickup = origin - projected if grid[0] > begin else 0
                grid[0], points[0] = begin, origin
    if groove:
        grid = swing(grid)
    return WarpMap(points, grid * frames_per_beat, levels, fixed=fixed, seek=seek, pickup=pickup)


def repitch(audio, warp, first, last, source_rate):
    """Overlap the two tape heads over 12 ms of the incoming source."""
    points, grid, levels, speeds = warp.points, warp.grid, warp.levels, warp.tape_speeds
    result = np.zeros((2, last-first), dtype=np.float32)
    starts = np.rint(grid).astype(int)
    for i, (start, end) in enumerate(pairwise(np.r_[starts, last])):
        width = min(start - first, round(.012 * source_rate / speeds[i]))
        left = start - width
        origin = points[i] + (left - grid[i]) * speeds[i]
        mix_read(result[:, left-first:end-first], audio, origin, speeds[i], levels[i], width)
    return result


def mix_read(dest, audio, source, speed, gain, fade, *, elapsed=0, blend="linear"):
    """Blend a new constant-speed read into the outgoing head's overlap."""
    length = dest.shape[1]
    if abs(speed - 1) < 1e-10 and abs(round(source) - source) < 1e-6:
        data = read_frames(audio, round(source), length)
    else:
        data = pitched_read(audio, source, speed, length)
    data *= gain
    count = min(length, fade - elapsed)
    if count > 0 and blend == "equal_power":
        # Quadrature oscillator with staggered sine and cosine updates.
        # Sample both phases directly, sharing the normalization at t=0.
        angle = np.pi / (2 * (fade + 2))
        phase = np.arange(count) * angle
        scale = math.cos(angle / 2)
        data[:, :count] *= np.sin(phase) / scale
        dest[:, :count] *= np.cos(phase + angle / 2) / scale
    elif count > 0:
        ramp = np.arange(elapsed, elapsed + count) / fade
        data[:, :count] *= ramp
        if blend == "linear":
            dest[:, :count] *= 1 - ramp
    dest += data


def snap_boundaries(audio, source_rate):
    """Find similar waveforms at successive rising crossings for Tones."""
    from scipy.signal import correlate

    x = audio[0]
    width = max(1, int(.03 * source_rate))
    points = [0]
    while points[-1] + width < len(x):
        start = points[-1]
        block = x[start:start + 2*width].astype(float)
        # Find the initial phase anywhere in the first window. Subsequent
        # matches must advance by more than half a window.
        first = width // 2 + 1 if start else 0
        search = block[first:width+2]
        candidates = first + np.flatnonzero((search[:-1] <= 0) & (search[1:] > 0))
        hop = width
        if len(candidates) and candidates[0] > 0:
            if len(block) < 2*width:
                block = np.pad(block, (0, 2*width - len(block)))
            # Minimize squared distance without copying every candidate window.
            dot = correlate(block, block[:width], mode="valid", method="fft")
            energy = np.r_[0, np.cumsum(block * block)]
            error = energy[width:] - energy[:-width] - 2 * dot
            hop = candidates[np.argmin(error[candidates])]
        points.append(start + hop)
    return np.array([*points, len(x)])


def grain_step(speed):
    # The reader has 32 fractional bits. At 2x it takes two equal half steps.
    phase = round(speed * PHASE_UNIT)
    if speed >= HALFBAND_THRESHOLD:
        phase -= phase % 2
    return phase / PHASE_UNIT


def grain_duration(span, speed, origin=0, *, read_step=None):
    # Count whole output frames through the first source position at or
    # beyond the boundary. A continuous read uses absolute positions. A
    # restarted reader advances its own fixed-point phase from zero.
    endpoint = origin + math.ceil(span / speed) * speed
    return max(1, int((endpoint - origin) / (read_step or speed)))


def granular_audio(audio, source_rate, warp, clip, first, last, speed_at, snaps, rng):
    """Follow the warp map with grain centers. Pitch controls the read speed within each grain."""
    texture = clip["warp_mode"] == "texture"
    slopes = np.diff(warp.points) / np.diff(warp.grid)

    def mapped(frame):
        i = warp.grid[1:-1].searchsorted(frame)
        return warp.points[i] + (frame - warp.grid[i]) * slopes[i]

    def level(frame):
        return warp.levels[max(0, warp.grid.searchsorted(frame, "right") - 1)]

    output = np.zeros((2, last - first), dtype=np.float32)
    start = first
    source = round(mapped(first) * PHASE_UNIT) / PHASE_UNIT
    speed = speed_at(first)
    read_step = grain_step(speed)
    if speed == 1:
        source = math.floor(source)
    minimum = source + int(.0075 * source_rate)
    gain = level(first)
    fade = 0
    ms = clip["grain_ms"]
    spread = clip.get("fluctuation", 0) / 100
    if texture:
        size = opening = max(1, int(ms * .001 * source_rate))
    else:
        size = min(100, max(12, ms)) * .001 * source_rate
        # Play through the opening attack before the first full pitch period.
        left = min(snaps.searchsorted(minimum), len(snaps) - 2)
        opening = snaps[left + 1] - source

    def emit(end):
        mix_read(output[:, start-first:end-first], audio, source, read_step, gain, fade,
                 blend="equal_power" if texture else "linear")

    frame = first + grain_duration(opening, speed, source)
    tolerance = int(.002 * source_rate)
    while frame < last:
        step = speed_at(frame)
        accent = level(frame)
        width = size * rng.uniform(1 - spread, 1 + spread) if rng else size
        # The outgoing grain sets the time of the crossfade center.
        # Back up from that point at the incoming pitch.
        half = .5 * width / speed
        target = max(minimum, mapped(frame + half) - half * step)
        if texture:
            head = math.floor(target + 1e-7)
            span = width
        else:
            # Choose the last snap at or before the nearest source frame.
            # Rounding down can repeat a full grain at a rate boundary.
            target = round(target)
            if target >= snaps[-1]:
                break
            index = max(left, snaps.searchsorted(target, "right") - 1)
            head = snaps[index]
            end = max(index + 1, snaps.searchsorted(head + width, "right") - 1)
            span = snaps[end] - head
        # Continue through nearby boundaries. Compare the incoming head to
        # the far edge of the sample under the current fixed-point reader.
        edge = source + (frame - start) * read_step + 1
        if step == speed and accent == gain and abs(head - edge) <= tolerance:
            frame += grain_duration(span, step, head)
            continue

        overlap = int(span / step) if texture else int(span / step / 2)
        emit(frame + overlap)
        start, source, speed, gain, fade = frame, head, step, accent, overlap
        read_step = grain_step(speed)
        frame += overlap + 1 if texture else grain_duration(span, step, read_step=read_step)
    emit(last)
    return output


def repeat_bounds(snaps, source, limit, speed, turn):
    """Snap the second half of the slice to analysis points, leaving overlap at the turn."""
    def previous(frame):
        index = snaps.searchsorted(frame, side="right")
        return snaps[index - 1] if index else frame

    left = previous((source + limit) / 2)
    right = previous(limit - turn * speed)
    if right <= left:
        # A short slice may have just one usable interval. Read through
        # its last sample and shorten the overlap to the available tail.
        index = snaps.searchsorted(left, side="right")
        right = snaps[index] - 1 if index < len(snaps) else limit
        if right < limit:
            turn = max(turn // 2, round((limit - right) / speed))
    return left, right, turn


def wrap_read(position, left, right):
    """Resume a trimmed slice inside the final pass, counting elapsed repeats."""
    if position <= right or right <= left:
        return position, 0
    count = math.ceil((position - right) / (right - left) - 1e-8)
    return position - count * (right - left), count


def turn_time(span, speed):
    # A skipping read turns on the last frame before the snap point.
    # Round each leg separately so its phase repeats on every pass.
    return math.ceil(round(span / speed, 8)) - 1 if speed > 1 else math.floor(span / speed)


def gated_fade(finish, stop, width, span, available, played):
    """The gate silences further passes but their clock still cues the next fade."""
    if stop <= finish + width:
        return finish - width, width
    stride = span - width
    if stride <= 0:
        return stop - width, width
    # Count silent passes up to the overlap before the next trigger.
    count = math.ceil((stop - finish - width) / stride)
    if available > played + count * span:
        return stop - width, width
    elapsed = count * stride
    if elapsed < width:  # The outgoing pass is still fading.
        onset = finish + elapsed
        return onset, min(width, stop - onset)
    return min(stop, finish + elapsed) - width, width


def beats_audio(audio, source_rate, warp, speeds, clip, first, last, rate, snaps):
    """Read at the slice's pitch. Loop only the tail that needs stretching."""
    points, grid = warp.points, warp.grid
    starts = np.rint(grid).astype(int)
    # Keep fractional trigger phase for interpolated reads. At native
    # speed the read head always addresses a whole source frame.
    hits = points.astype(float, copy=True)
    hits[:-1] += (starts[:-1] - grid[:-1]) * speeds
    np.floor(hits[:-1] + 1e-8, where=speeds == 1, out=hits[:-1])
    output = np.zeros((2, last - first), dtype=np.float32)
    mode = clip.get("transient_loop", "alternate")
    envelope = clip.get("transient_envelope", 100)
    # The measured exponential time constant spans 15.5 to 620 ms.
    decay = rate * .0155 * 40 ** (envelope / 100)
    edge = round(rate * .010)

    def grain(end, anchor, head, step):
        # Each grain inherits the overlap scheduled by its predecessor.
        left, right = max(first, begin), min(last, end)
        if left < right:
            origin = head + (left - anchor) * step
            mix_read(output[:, left-first:right-first], audio, origin, step, warp.levels[i], fade,
                     elapsed=left - begin, blend="fade_in" if mode == "off" else "linear")

    tails = []
    begin, fade = max(first, starts[0]), 0
    continued = None
    for i, (start, stop) in enumerate(pairwise(starts)):
        source, limit = hits[i:i+2]
        speed = speeds[i]
        length = round((limit - source) / speed)
        duration = stop - start
        if min(length, duration) <= 0:
            continue
        seeking = i == 0 and (start < first or warp.seek is not None)
        cursor, head = start, source
        if seeking:
            cursor = first
            head = warp.seek if warp.seek is not None else source + (first - start) * speed
        if mode == "off":
            width = min(edge, duration, length)
            span = turn_time(points[i+1] - points[i], speed)
            if seeking:
                if length <= edge or first >= stop - width:
                    continue
                # On entry even a gated slice can resume in a later pass.
                head, _ = wrap_read(head, round(points[i]), round(points[i+1]) - width * speed)
                if speed == 1:
                    head = math.floor(head + 1e-8)
                length = round((limit - head) / speed)
            finish = min(stop, cursor + length)
            grain(finish, cursor, head, speed)
            lo, hi = max(first, finish-width), min(last, finish)
            if lo < hi:
                output[:, lo-first:hi-first] *= (finish - np.arange(lo, hi)) / width
            available, played = stop - cursor, length
            if speed > 1:
                # Count the partial output frame at the start of a skipping read.
                available = math.floor(grid[i+1] + .5) - (first if seeking else math.floor(grid[i]))
                played = turn_time(points[i+1] - head, speed) if seeking else span
            begin, fade = gated_fade(finish, stop, width, span, available, played)
            tail = max(start, first)
        else:
            turn = round(source_rate * .015 / speed)
            width = min(round(source_rate * .012 / speed), duration)
            transition = stop - width
            uninterrupted = continued is not None and abs(continued - source) < .002 * source_rate
            if uninterrupted:
                # Keep the preceding read's phase and the new slice's clock.
                head = continued
                source = points[i] + (start - grid[i]) * speed
            elif seeking:
                if min(length, stop - first) <= turn:
                    continue
                if speed == 1:
                    head = math.floor(head + 1e-8)

            # Reserve the full switch time before snapping the loop.
            direction = speed
            deadline = min(last, transition - turn)
            period = 0
            if length > width and turn:
                left, right, turn = repeat_bounds(snaps, source, limit, speed, turn)
                period = turn_time(right - left, speed)
            if period > 0:
                skipped = 0
                if seeking:
                    # Start directly on the next slice if its pre-roll reaches the loop.
                    remaining = stop - first
                    if warp.fixed and first - start >= remaining and limit - remaining * speed >= left:
                        continue
                    head, skipped = wrap_read(head, left, right)
                if uninterrupted:
                    change = math.floor(grid[i] + (right - points[i]) / speed)
                else:
                    anchor = head - warp.pickup if i == 0 and not seeking else head
                    change = cursor + turn_time(right - anchor, speed)
                # Only fixed divisions require complete repeats.
                if warp.fixed:
                    repeats = max(0, (duration - length) // period) - skipped
                    if repeats < 0:
                        continue
                    deadline = min(deadline, change + repeats * period)
                while duration > length and change < deadline:
                    grain(change + turn, cursor, head, direction)
                    direction = -direction if mode == "alternate" else speed
                    head = right if direction < 0 else left
                    begin = cursor = change
                    fade = turn
                    change += period
                transition = min(transition, change)
            if seeking and transition <= first:
                begin, fade = first, 0
                continue
            grain(transition + width, cursor, head, direction)
            continued = head + (stop - cursor) * speed if direction > 0 else None
            if i == 0 and length < width:
                # An opening pickup shorter than the overlap has no prior
                # head. Start it at the incoming slice's pre-roll position.
                entry = grid[i+1] - (points[i+1] - points[i]) / speed
                first_read = round(entry) + (speed > 1)
                hits[i+1] = source + (stop - first_read) * speed
            begin, fade = transition, width
            tail = start + length
        if envelope < 100 and tail < stop:
            tails.append((tail, stop))
    for tail, stop in tails:
        lo, hi = max(first, tail), min(last, stop)
        if lo < hi:
            output[:, lo-first:hi-first] *= np.exp(-np.arange(lo-tail+1, hi-tail+1) / decay)
    return output


def mapped_audio(clip, audio, source_rate, frames_per_beat, rate, frames, preroll, hits, snaps):
    lanes = clip.get("envelopes", {})
    mode = clip.get("warp_mode", "beats")
    tape = mode == "repitch"
    granular = mode in ("tones", "texture")
    # Keep one random sequence across loop passes.
    rng = np.random.default_rng(clip.get("seed", 0)) if mode == "texture" and clip["fluctuation"] else None
    pitch = None if tape else lanes.get("pitch")
    transpose = clip.get("transpose", 0)
    # The first output sample may already be partway through a source frame.
    delay = 0 if tape else timeline_frame(clip["start"], frames_per_beat) - clip["start"] * frames_per_beat

    def render(first, last, origin):
        # The trim is continuous even when the output buffer begins on a
        # rounded frame. Loop runs already use the sampled local clock.
        phase = 0 if tape or clip["loop"] else first - (origin - preroll)
        warp = warp_map(
            clip, hits, source_rate, frames_per_beat, first - phase, last - phase, audio.shape[1], rate)
        if tape:
            return repitch(audio, warp, first, last, source_rate)
        warp.grid += phase

        def pitch_at(position, stride=None):
            if not pitch:
                return transpose
            if "offset" in pitch:
                position = local_frames(pitch, position - origin, frames_per_beat)
            shift = sample_lane(pitch["points"], position, frames_per_beat, stride=stride)
            return np.clip(transpose + shift, -48, 48)

        if granular:
            # Tones uses the outgoing grain's last frame, Texture the next
            # grain's first. Both look ahead by a tenth of a beat.
            def speed_at(frame):
                if mode == "tones":
                    frame -= 1
                semitones = pitch_at(min(frame + .1 * frames_per_beat, last - 1), stride=200)
                return (source_rate / rate) * float(SEMITONE ** np.float32(semitones))

            return granular_audio(audio, source_rate, warp, clip, first, last, speed_at, snaps, rng)

        # Beats samples the pitch envelope just inside each slice.
        grid = warp.grid[:-1]
        sample_at = np.where(grid < first + .005 * rate, first + .1 * frames_per_beat, grid + .075 * frames_per_beat)
        speeds = np.broadcast_to(np.exp2(pitch_at(sample_at) / 12) * source_rate / rate, grid.shape)
        return beats_audio(audio, source_rate, warp, speeds, clip, first, last, rate, snaps)

    offset = clip["offset"]
    if not tape:
        offset = round(offset * TIME_TICKS) / TIME_TICKS
    origin = offset * frames_per_beat + delay

    def positions_for(settings):
        return local_frames(settings, np.arange(frames) - preroll + delay, frames_per_beat)

    if clip["loop"]:
        positions = positions_for(clip)
        end = math.ceil(clip["loop_end"] * frames_per_beat)
        indices = np.minimum(np.floor(positions + .5 + 1e-8).astype(np.int64), end - 1)
        # Granular modes start the next read before the wrap. Tape and
        # Beats can reuse the loop unless pitch has an independent clock.
        span = (clip["loop_end"] - clip["loop_start"]) * frames_per_beat
        runs = split_loops(indices) if granular or (pitch and "offset" in pitch) else [indices]
        output = np.empty((2, frames), dtype=np.float32)
        cursor = 0
        for run in runs:
            overlap = min(cursor, int(.004 * rate), int(span)) if granular else 0
            first = run.min() - overlap
            chunk = render(first, run.max() + 1, run[0] - cursor + preroll)
            if overlap:
                tail = output[:, cursor-overlap:cursor]
                tail += (chunk[:, :overlap] - tail) * fade(overlap, None)
            np.take(chunk, run - first, axis=1, out=output[:, cursor:cursor+len(run)])
            cursor += len(run)
    else:
        first = math.floor(origin - preroll + .5)
        output = render(first, first + frames, origin)
    if gain := lanes.get("gain"):
        if "offset" in gain:
            positions = positions_for(gain)
        elif not clip["loop"]:
            positions = origin + np.arange(frames) - preroll
        level = sample_lane(gain["points"], positions, frames_per_beat)
        travel = smooth_lane(np.clip((1 + level) / 2, 0, 1), max(1, round(.00028 * rate)))
        output *= np.where(travel <= 1e-10, 0, 10 ** (send_db(travel) / 20))
    return output


def fade(length, shape, *, outgoing=False):
    # Both automatic and drawn fades interpolate gains at 32-frame
    # intervals from the start of the fade, with a short final interval.
    positions = np.append(np.arange(0, length, 32), length)
    progress = positions / length
    if outgoing:
        progress = 1 - progress
    # Skew bends the time axis twice. Slope bows the cubic towards or
    # away from full gain, symmetrically for the two edges.
    skew, slope = shape or (0, 0)
    if skew:
        for _ in range(2):
            progress += (skew if outgoing else -skew) * progress * (1-progress)
    gains = progress * progress * (3 - 2 * progress)
    if slope:
        bend = progress * (1-progress)
        gains += slope * bend**2 * (3 + 4*bend)
    return np.interp(np.arange(length), positions, gains)


def timeline_frame(beat, frames_per_beat):
    # A clip boundary takes effect at the first sample on or after its beat.
    return math.ceil(round(beat * frames_per_beat, 8))


def apply_fades(audio, clip, entry, frames_per_beat):
    # Crossfades start in the incoming clip's preroll. Fade starts snap
    # forward, but duration counts only whole frames in the beat interval.
    start, end = clip["start"], clip["end"]
    edges = (("in", entry, start if entry < start else start + clip["fade_in"]),
             ("out", end - clip["fade_out"], end))
    frames = audio.shape[1]
    origin = timeline_frame(entry, frames_per_beat)
    for edge, left, right in edges:
        duration = (right - left) * frames_per_beat
        if clip.get("default_fade_" + edge):
            duration = round(clip["fade_" + edge] * frames_per_beat, 8)
        count = min(frames, int(duration))
        if count:
            pos = max(0, min(frames-count, timeline_frame(left, frames_per_beat) - origin))
            audio[:, pos:pos+count] *= fade(count, clip.get("fade_" + edge + "_shape"), outgoing=edge == "out")
            if edge == "out":
                audio[:, pos+count:] = 0


def track_audio(clips, root, rate, tempo):
    frames_per_beat = 60 * rate / tempo
    schedule = [(clip, timeline_frame(clip["end"], frames_per_beat)) for clip in clips]
    end = max((stop for _, stop in schedule), default=0)
    buffer = np.zeros((2, max(1, end)), dtype=np.float32)

    @cache
    def sample(path):
        return load_sample(root / path)

    @cache
    def analyze(path, detector):
        return detector(*sample(path))

    for clip, stop in schedule:
        entry = clip["start"] - clip.get("crossfade_in", 0)
        start = timeline_frame(entry, frames_per_beat)
        begin = max(0, start)
        if stop <= begin or not clip["gain"]:
            continue
        path = clip["sample"]
        source, source_rate = sample(path)
        frames = stop - start
        if "warp_markers" in clip:
            preroll = timeline_frame(clip["start"], frames_per_beat) - start
            mode = clip.get("warp_mode", "beats")
            if mode == "tones" and "snap_points" not in clip:
                snaps = analyze(path, snap_boundaries)
            else:
                snaps = np.rint(np.asarray(clip.get("snap_points", ())) * source_rate)
            if "onsets" not in clip and (clip.get("groove") or (mode == "beats" and not clip.get("preserve"))):
                hits = analyze(path, attacks)
            else:
                hits = np.asarray(clip.get("onsets", ())) * source_rate
            audio = mapped_audio(clip, source, source_rate, frames_per_beat, rate, frames, preroll, hits, snaps)
        else:
            # Unwarped clip envelopes are dormant. Transpose changes the source
            # increment, including the distance covered during crossfade preroll.
            speed = 2 ** (clip.get("transpose", 0) / 12)
            phase = start - clip["start"] * frames_per_beat
            offset = round(clip["offset"] * rate + phase * speed, 8)
            available = source.shape[1] * rate / source_rate
            if speed != 1:
                available = min(available, clip["loop_end"] * rate)
            frames = min(frames, math.ceil((available - offset) / speed))
            stop = start + frames
            if stop <= begin:
                continue
            audio = resample(source, source_rate, rate, offset, frames, speed)
        audio *= clip["gain"]
        apply_fades(audio, clip, entry, frames_per_beat)
        buffer[:, begin:stop] += audio[:, begin - start:]
    return buffer, max(0, end) / rate
