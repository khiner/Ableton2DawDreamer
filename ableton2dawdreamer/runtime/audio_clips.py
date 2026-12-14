"""Render portable Arrangement audio before the track's first insert."""

from functools import cache
import math

import dawdreamer as daw
import numpy as np
import soundfile as sf

from .automation import envelope_positions, send_db, smooth_lane


def load_sample(path):
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError(f"{path}: expected finite mono or stereo audio")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return audio.T, source_rate


def read_frames(audio, start, stop):
    """Read the source with silence on either side of the file."""
    first, last = max(0, start), min(audio.shape[1], stop)
    result = np.zeros((2, stop - start), dtype=np.float32)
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


def resample(audio, source_rate, rate, offset, frames, speed=1):
    """Read Hi-Q audio starting at a fractional output-frame offset."""
    if speed != 1:
        scale = source_rate / rate
        return pitched_read(audio, offset * scale, speed * scale, frames)
    if source_rate == rate:
        start = math.floor(offset)
        return read_frames(audio, start, start + frames)
    from scipy.signal import upfirdn

    # Large reductions interpolate at twice the destination rate before
    # decimation. The allpass state starts fresh at each clip boundary.
    factor = 2 if source_rate > 1.25 * rate else 1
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
    """Read an unwarped clip at its new speed, preserving the trim in source time."""
    # Pre-filter very large reductions before the normal Hi-Q interpolation.
    if step > 2.5:
        from scipy.signal import resample_poly
        down = math.ceil(step / 2.5)
        # Align to the decimation grid and keep only the filter context.
        left = max(0, math.floor(start / down) - 24) * down
        right = (math.ceil((start + frames * step) / down) + 24) * down
        audio = resample_poly(audio[:, left:right], 1, down, axis=1)
        start, step = (start - left) / down, step / down
    factor = 2 if step > 1.25 else 1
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


def stretch(audio, start, frames, ratio, rate, pitch=0):
    if not pitch and math.isclose(ratio, 1, rel_tol=1e-9):
        first = math.floor(start + .5)
        return read_frames(audio, first, first + frames)

    # Rubber Band in DawDreamer 0.9.0 starts without input padding or delay
    # compensation. Warm it up with neighboring audio before taking the span.
    speed = 2 ** (pitch / 12)
    guard = math.ceil(4096 * max(speed, 1 / speed))
    first = math.floor(start) - guard
    last = math.ceil(start + frames / ratio) + guard
    data = read_frames(audio, first, last)
    engine = daw.RenderEngine(rate, 128)
    processor = engine.make_playbackwarp_processor("warp", np.ascontiguousarray(data))
    processor.loop_on = False
    processor.end_marker = math.inf
    processor.time_ratio = ratio
    processor.transpose = pitch
    processor.set_options(0x20000000 | 0x10000000)  # EngineFiner | ChannelsTogether
    # Approximate R3's analysis delay in output frames. It resamples before
    # stretching for upward shifts and after for downward shifts.
    delay = 2200 * (1 - ratio * speed) / min(1, speed)
    crop = round((start - first) * ratio + delay)
    if not engine.load_graph([(processor, [])]) or not engine.render((crop + frames + 1) / rate):
        raise RuntimeError("DawDreamer could not stretch an Arrangement audio clip")
    return engine.get_audio()[:, crop:crop + frames]


def local_frames(settings, elapsed, frames_per_beat):
    """Map elapsed frames to the local clock of a clip or an independent envelope."""
    positions = elapsed + settings["offset"] * frames_per_beat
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


def envelope(lane, frames_per_beat, positions):
    points = lane["points"]
    frames = np.array([p[0] for p in points]) * frames_per_beat
    if any(len(p) > 2 for p in points):
        # Curve inversion expects increasing coordinates within each pass.
        positions = np.concatenate([envelope_positions(frames, points, run)
                                    for run in split_loops(positions)])
    return np.interp(positions, frames, [p[1] for p in points])


def split_loops(positions):
    return np.split(positions, np.flatnonzero(np.diff(positions) < 0) + 1)


def attacks(audio, rate):
    """Estimate Beats slice starts from rises in short-window stereo power."""
    from scipy.signal import find_peaks
    hop = round(.0025 * rate)
    # Compare the next 10 ms with the preceding 10 ms, including silence
    # before the file so a hit on the first sample can be detected.
    power = np.einsum("ij,ij->j", audio, audio)
    power = np.add.reduceat(power, np.arange(0, len(power), hop)) / (2 * hop)
    energy = np.convolve(np.pad(power, (5, 4)), np.ones(4), mode="valid") + 1e-10
    rise = energy[4:] / energy[:-4]
    peaks, _ = find_peaks(rise, height=3, distance=round(.04 * rate / hop))
    # Refine the coarse energy crossing to the first sample of the attack.
    edges = []
    for peak in peaks:
        left = max(0, (peak - 2) * hop)
        window = np.max(np.abs(audio[:, left:left + 5 * hop]), axis=0)
        edges.append(left + np.argmax(window > .05 * window.max()))
    return np.array(edges, dtype=np.int64)


def preserve_attacks(buffer, audio, hits, times, pitches, rate):
    """Use the pitched source at each attack and stretch the sustain."""
    before, after, fade = (round(t * rate) for t in (.014, .026, .005))
    ramp = np.linspace(0, 1, fade)
    blend = np.r_[ramp, np.ones(before + after - 2 * fade), ramp[::-1]]
    for hit, time, pitch in zip(hits, times, pitches):
        center = round(time)
        left = max(0, center - before)
        right = min(buffer.shape[1], center + after)
        if left >= right:
            continue
        speed = 2 ** (pitch / 12)
        offset = hit + (left - time) * speed
        attack = pitched_read(audio, offset, speed, right - left)
        start = left - center + before
        region = buffer[:, left:right]
        region += (attack - region) * blend[start:start + right - left]


def stretch_spans(audio, rate, markers, starts, pitches, last):
    """Anchor a new Rubber Band read at each marker or change of pitch."""
    targets, sources, ratios = markers
    knots = np.rint(targets[1:-1]).astype(np.int64)
    starts = np.rint(starts).astype(np.int64)
    first = starts[0]
    changes = starts[1:][np.diff(pitches) != 0]
    edges = np.unique(np.clip(np.r_[first, knots, changes, last], first, last))
    widths = np.pad(np.diff(edges), 1)
    # Blend the two locally anchored reads around a marker. A transient can
    # otherwise fall just outside both reads because of stretcher residuals.
    overlaps = np.minimum(np.minimum(widths[:-1], widths[1:]) // 2, round(.004 * rate))
    buffer = np.zeros((2, last - first), dtype=np.float32)
    for begin, end, fade_in, fade_out in zip(edges, edges[1:], overlaps, overlaps[1:]):
        i = np.searchsorted(knots, begin, side="right")
        ratio = ratios[i]
        pitch = pitches[np.searchsorted(starts, begin, side="right") - 1]
        source_start = sources[i] + (begin - targets[i]) / ratio
        # Outside the mapped extent the file is silent. Clamp the rendered
        # region before stretching so a trim far past EOF stays inexpensive.
        left = max(begin - fade_in, math.ceil(begin - source_start * ratio))
        right = min(end + fade_out, math.ceil(begin + (audio.shape[1] - source_start) * ratio))
        if left >= right:
            continue
        segment = stretch(audio, source_start + (left - begin) / ratio, right - left, ratio, rate, pitch)
        for boundary, width, direction in ((begin, fade_in, 1), (end, fade_out, -1)):
            lo, hi = max(left, boundary - width), min(right, boundary + width)
            if lo < hi:
                ramp = width + direction * np.arange(lo - boundary, hi - boundary)
                segment[:, lo-left:hi-left] *= ramp / (2 * width)
        buffer[:, left - first:right - first] += segment
    return buffer


def mapped_audio(clip, audio, frames_per_beat, rate, frames, preroll, hits):
    beats, seconds = np.asarray(clip["warp_markers"], dtype=np.float64).T
    targets, sources = beats * frames_per_beat, seconds * rate
    ratios = np.diff(targets) / np.diff(sources)
    markers = targets, sources, ratios
    # Map detected attacks once, extending the outermost marker slopes.
    spans = np.searchsorted(sources[1:-1], hits)
    times = targets[spans] + (hits - sources[spans]) * ratios[spans]
    lanes = clip.get("envelopes", {})
    pitch = lanes.get("pitch")
    transpose = clip.get("transpose", 0)

    def render(first, last, origin):
        # Beats holds pitch between attacks. Sample just inside each new slice.
        region = slice(*np.searchsorted(times, [first, last]))
        starts = np.r_[first, times[region]]
        if pitch:
            sample_at = starts + .075 * frames_per_beat
            sample_at[starts < first + .005 * rate] = first + .1 * frames_per_beat
            if "offset" in pitch:
                sample_at = local_frames(pitch, sample_at - origin, frames_per_beat)
            pitches = np.clip(transpose + envelope(pitch, frames_per_beat, sample_at), -48, 48)
        else:
            pitches = np.full(len(starts), transpose)
        result = stretch_spans(audio, rate, markers, starts, pitches, last)
        if len(starts) > 1 and np.any(pitches):
            preserve_attacks(result, audio, hits[region], times[region] - first, pitches[1:], rate)
        return result

    origin = clip["offset"] * frames_per_beat
    if clip["loop"]:
        positions = local_frames(clip, np.arange(frames) - preroll, frames_per_beat)
        end = math.ceil(clip["loop_end"] * frames_per_beat)
        indices = np.minimum(np.floor(positions + .5 + 1e-8).astype(np.int64), end - 1)
        # Linked pitch repeats with the audio. Only an independent pitch
        # envelope needs a separate stretch for each pass through the loop.
        runs = split_loops(indices) if pitch and "offset" in pitch else [indices]
        output = np.empty((2, frames), dtype=np.float32)
        cursor = 0
        for run in runs:
            first = run.min()
            chunk = render(first, run.max() + 1, run[0] - cursor + preroll)
            np.take(chunk, run - first, axis=1, out=output[:, cursor:cursor+len(run)])
            cursor += len(run)
    else:
        first = math.floor(origin - preroll + .5)
        output = render(first, first + frames, origin)
    if gain := lanes.get("gain"):
        if "offset" in gain:
            positions = local_frames(gain, np.arange(frames) - preroll, frames_per_beat)
        elif not clip["loop"]:
            positions = origin + np.arange(frames) - preroll
        level = envelope(gain, frames_per_beat, positions)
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
    def sample(path, mapped):
        audio, sr = load_sample(root / path)
        if mapped and sr != rate:
            length = math.ceil(audio.shape[1] * rate / sr)
            return resample(audio, sr, rate, 0, length), rate
        return audio, sr

    @cache
    def sample_attacks(path):
        return attacks(sample(path, True)[0], rate)

    for clip, stop in schedule:
        entry = clip["start"] - clip.get("crossfade_in", 0)
        start = timeline_frame(entry, frames_per_beat)
        begin = max(0, start)
        if stop <= begin or not clip["gain"]:
            continue
        mapped = "warp_markers" in clip
        source, source_rate = sample(clip["sample"], mapped)
        frames = stop - start
        if mapped:
            preroll = timeline_frame(clip["start"], frames_per_beat) - start
            pitched = clip.get("transpose") or "pitch" in clip.get("envelopes", {})
            hits = sample_attacks(clip["sample"]) if pitched else np.empty(0, dtype=int)
            audio = mapped_audio(clip, source, frames_per_beat, rate, frames, preroll, hits)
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
