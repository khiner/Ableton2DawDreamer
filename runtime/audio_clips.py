"""Render portable Arrangement audio before the track's first insert."""

import math

import dawdreamer as daw
import numpy as np
import soundfile as sf


def load_sample(path, rate):
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError(f"{path}: expected finite mono or stereo audio")
    if source_rate != rate:
        from scipy.signal import firwin, resample_poly

        divisor = math.gcd(source_rate, rate)
        up, down = rate // divisor, source_rate // divisor
        band = max(up, down)
        lowpass = firwin(64 * band + 1, 1 / band, window=("kaiser", 12)).astype(np.float32)
        audio = resample_poly(audio, up, down, axis=0, window=lowpass)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return audio.T, source_rate


def read_frames(audio, start, stop):
    """Read the source with silence on either side of the file."""
    first, last = max(0, start), min(audio.shape[1], stop)
    if first >= last:
        return np.zeros((2, stop - start), dtype=np.float32)
    region = audio[:, first:last]
    return (region.copy() if first == start and last == stop
            else np.pad(region, ((0, 0), (first - start, stop - last))))


def read_fractional(audio, offset, frames):
    """Retain a clip's source phase when resampling put its trim off-grid."""
    first = math.floor(offset)
    radius = 16
    taps = np.sinc(np.arange(-radius, radius + 1) - (offset - first))
    taps *= np.kaiser(len(taps), 10)
    taps = (taps / taps.sum()).astype(np.float32)
    region = read_frames(audio, first - radius, first + frames + radius)
    result = np.stack([np.convolve(channel, taps[::-1], mode="valid") for channel in region])
    result[:, :max(0, -first)] = 0
    result[:, max(0, audio.shape[1] - first):] = 0
    return result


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


def clip_audio(clip, audio, source_rate, frames_per_beat, rate, frames, preroll):
    warped = "warp_markers" in clip
    scale = frames_per_beat if warped else rate
    offset = clip["offset"] * scale - preroll
    if not clip["loop"]:
        if warped:
            first = math.floor(offset + .5)
            return warp_source(audio, clip["warp_markers"], frames_per_beat, rate, first, first + frames)
        offset = round(offset, 8)
        first = math.floor(offset)
        if source_rate != rate and offset != first:
            return read_fractional(audio, offset, frames)
        # Live starts a same-rate fractional trim at the preceding media frame.
        return read_frames(audio, first, first + frames)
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


def fade(distance, length, *, default=False, outgoing=False):
    # Live interpolates the cubic at 32-frame intervals from the fade start.
    positions = distance
    if default:
        positions = np.append(np.arange(0, length, 32), length)
        if outgoing:
            positions = length - positions[::-1]
    progress = positions / length
    gains = progress * progress * (3 - 2 * progress)
    return np.interp(distance, positions, gains) if default else gains


def timeline_frame(beat, frames_per_beat):
    # A clip boundary takes effect at the first sample on or after its beat.
    return math.ceil(round(beat * frames_per_beat, 8))


def track_audio(clips, root, rate, tempo):
    frames_per_beat = 60 * rate / tempo
    schedule = [(clip, timeline_frame(clip["end"], frames_per_beat)) for clip in clips]
    end = max((stop for _, stop in schedule), default=0)
    buffer = np.zeros((2, max(1, end)), dtype=np.float32)
    samples = {}
    for clip, stop in schedule:
        marker = timeline_frame(clip["start"], frames_per_beat)
        start = timeline_frame(clip["start"] - clip.get("crossfade_in", 0), frames_per_beat)
        begin = max(0, start)
        if stop <= begin or not clip["gain"]:
            continue
        sample = clip["sample"]
        if sample not in samples:
            samples[sample] = load_sample(root / sample, rate)
        frames = stop - start
        preroll = marker - start
        source, source_rate = samples[sample]
        audio = clip_audio(clip, source, source_rate, frames_per_beat, rate, frames, preroll)
        audio *= clip["gain"]
        if preroll:
            audio[:, :preroll] *= fade(np.arange(preroll), preroll)
        # The incoming fade starts at the clip marker, after the crossfade lead-in.
        for edge, available, round_count in (("in", frames - preroll, math.ceil), ("out", frames, math.floor)):
            default = clip.get(f"default_fade_{edge}", False)
            length = clip[f"fade_{edge}"] * frames_per_beat
            if default:
                length = math.floor(round(length, 8))
            count = min(available, round_count(length))
            if count:
                outgoing = edge == "out"
                region = slice(-count, None) if outgoing else slice(preroll, preroll + count)
                distance = np.arange(count, 0, -1) if outgoing else np.arange(count)
                audio[:, region] *= fade(distance, length, default=default, outgoing=outgoing)
        buffer[:, begin:stop] += audio[:, begin - start:]
    return buffer, max(0, end) / rate
