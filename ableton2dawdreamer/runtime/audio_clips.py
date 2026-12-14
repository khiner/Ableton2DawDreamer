"""Render portable Arrangement audio before the track's first insert."""

from functools import cache
import math

import dawdreamer as daw
import numpy as np
import soundfile as sf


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


def resample(audio, source_rate, rate, offset, frames):
    """Read Hi-Q audio starting at a fractional output-frame offset."""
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


def stretch(audio, start, frames, ratio, rate):
    if math.isclose(ratio, 1, rel_tol=1e-9):
        first = math.floor(start + .5)
        return read_frames(audio, first, first + frames)

    # Rubber Band in DawDreamer 0.9.0 starts without input padding or delay
    # compensation. Warm it up with neighboring audio before taking the span.
    guard = 4096
    first = math.floor(start) - guard
    last = math.ceil(start + frames / ratio) + guard
    data = read_frames(audio, first, last)
    engine = daw.RenderEngine(rate, 128)
    processor = engine.make_playbackwarp_processor("warp", np.ascontiguousarray(data))
    processor.loop_on = False
    processor.end_marker = math.inf
    processor.time_ratio = ratio
    processor.set_options(0x20000000 | 0x10000000)  # EngineFiner | ChannelsTogether
    # The R3 analysis window shifts transients by about this many output frames
    # at these rates. The residual shift depends on the input, so this is an
    # alignment approximation within each marker span.
    crop = round((start - first) * ratio + 2200 * (1 - ratio))
    if not engine.load_graph([(processor, [])]) or not engine.render((crop + frames + 1) / rate):
        raise RuntimeError("DawDreamer could not stretch an Arrangement audio clip")
    return engine.get_audio()[:, crop:crop + frames]


def warp_source(audio, markers, frames_per_beat, rate, first, last):
    # The first and last slopes continue beyond the outer markers. Render
    # each slope independently so stretcher read-ahead cannot move a marker.
    beats, seconds = np.asarray(markers, dtype=np.float64).T
    targets, sources = beats * frames_per_beat, seconds * rate
    knots = np.rint(targets[1:-1]).astype(np.int64)
    knots = np.clip(knots, first, last)
    edges = [first, *knots, last]
    widths = np.diff(edges)
    # Blend the two locally anchored reads around a marker. A transient can
    # otherwise fall just outside both reads because of stretcher residuals.
    overlaps = [0, *np.minimum(np.minimum(widths[:-1], widths[1:]) // 2, round(.004 * rate)), 0]
    buffer = np.zeros((2, last - first), dtype=np.float32)
    for i, (begin, end, fade_in, fade_out) in enumerate(zip(edges, edges[1:], overlaps, overlaps[1:])):
        if begin == end:
            continue
        ratio = (targets[i + 1] - targets[i]) / (sources[i + 1] - sources[i])
        source_start = sources[i] + (begin - targets[i]) / ratio
        # Outside the mapped extent the file is silent. Clamp the rendered
        # region before stretching so a trim far past EOF stays inexpensive.
        left = max(begin - fade_in, math.ceil(begin - source_start * ratio))
        right = min(end + fade_out, math.ceil(begin + (audio.shape[1] - source_start) * ratio))
        if left >= right:
            continue
        segment = stretch(audio, source_start + (left - begin) / ratio, right - left, ratio, rate)
        if fade_in:
            zero = begin - fade_in
            rising = np.arange(left - zero, min(right, begin + fade_in) - zero)
            segment[:, :len(rising)] *= rising / (2 * fade_in)
        if fade_out:
            zero = end + fade_out
            falling = np.arange(zero - max(left, end - fade_out), zero - right, -1)
            segment[:, segment.shape[1] - len(falling):] *= falling / (2 * fade_out)
        buffer[:, left - first:right - first] += segment
    return buffer


def mapped_audio(clip, audio, frames_per_beat, rate, frames, preroll):
    warped = "warp_markers" in clip
    scale = frames_per_beat if warped else rate
    offset = clip["offset"] * scale - preroll
    if not clip["loop"]:
        first = math.floor(offset + .5)
        return warp_source(audio, clip["warp_markers"], frames_per_beat, rate, first, first + frames)
    positions = offset + np.arange(frames, dtype=np.float64)
    start, end = clip["loop_start"] * scale, clip["loop_end"] * scale
    span = end - start
    if span <= 0:
        raise ValueError(f'{clip["sample"]}: expected an increasing Arrangement loop range')
    after = positions >= end - 1e-8
    wrapped = np.remainder(np.maximum(0, positions[after] - end), span)
    positions[after] = start + np.where(wrapped < span - 1e-8, wrapped, 0)
    indices = np.minimum(np.floor(positions + .5 + 1e-8).astype(np.int64), math.ceil(end) - 1)
    if warped:
        first, last = int(indices.min()), int(indices.max()) + 1
        mapped = warp_source(audio, clip["warp_markers"], frames_per_beat, rate, first, last)
        return np.take(mapped, indices - first, axis=1)
    valid = (indices >= 0) & (indices < audio.shape[1])
    buffer = np.zeros((2, frames), dtype=np.float32)
    buffer[:, valid] = audio[:, indices[valid]]
    return buffer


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

    for clip, stop in schedule:
        entry = clip["start"] - clip.get("crossfade_in", 0)
        start = timeline_frame(entry, frames_per_beat)
        begin = max(0, start)
        if stop <= begin or not clip["gain"]:
            continue
        mapped = clip["loop"] or "warp_markers" in clip
        source, source_rate = sample(clip["sample"], mapped)
        frames = stop - start
        if mapped:
            preroll = timeline_frame(clip["start"], frames_per_beat) - start
            audio = mapped_audio(clip, source, frames_per_beat, rate, frames, preroll)
        else:
            # The first output frame can fall a fraction of a frame into the clip.
            phase = start - clip["start"] * frames_per_beat
            offset = round(clip["offset"] * rate + phase, 8)
            frames = min(frames, math.ceil(source.shape[1] * rate / source_rate - offset))
            stop = start + frames
            if stop <= begin:
                continue
            audio = resample(source, source_rate, rate, offset, frames)
        audio *= clip["gain"]
        apply_fades(audio, clip, entry, frames_per_beat)
        buffer[:, begin:stop] += audio[:, begin - start:]
    return buffer, max(0, end) / rate
