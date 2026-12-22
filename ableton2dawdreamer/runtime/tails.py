"""Compute post-input effect ring-out in seconds at the current render rate."""

import cmath
import math
from functools import partial
from itertools import product

import numpy as np

from . import eq8_source, physical
from .automation import control_values
from .midi import midi_hz
from .parameters import DELAY_SIXTEENTHS, DYNAMICS


_FIXED_LATENCY = {"eq8_os": 16, "pedal_hq": 64, "corpus": 64, "dynamic_tube_hq": 4}

# Q curves measured from EQ Eight and Auto Filter. test_filter_curves checks
# interpolation against the Faust implementation at and between the knots.
_SHELF_Q = (
    (0.1, 0.3014), (0.25, 0.4418), (0.5, 0.6063), (0.707, 0.7071),
    (1, 0.8187), (2, 1.0675), (4, 1.3399), (8, 1.6258),
    (18, 1.9694),
)
_STEEP_Q = (
    (0.1, 2.06113), (0.15, 1.6895), (0.25, 1.376761), (0.38, 1.195388),
    (0.5, 1.100375), (0.7071, 1), (1, 0.916406), (1.4, 0.847615),
    (2, 0.78514), (3, 0.724439), (4, 0.686767), (6, 0.63987),
    (8, 0.610301), (12, 0.572982), (15, 0.554328), (18, 0.539964),
)
_AUTO_Q = (
    (0, 0.5), (0.1, 0.7219), (0.25, 1.1651), (0.375, 1.6959),
    (0.5, 2.49), (0.625, 3.808), (0.75, 6.423), (0.825, 9.7445),
    (0.9, 17.857), (0.95, 23.983), (0.99, 32.621), (1, 35.778),
)


def _eq_damping(q, curve):
    xs, ys = zip(*curve)
    return np.interp(math.log(q), np.log(xs), ys)


def _auto_q(resonance):
    xs, ys = zip(*_AUTO_Q)
    return math.exp(np.interp(resonance, xs, np.log(ys)))


def _pole_frames(pole):
    radius = abs(pole)
    return 0 if radius == 0 else math.ceil(math.log(1e-6) / math.log(radius))


def _one_pole_frames(rate, hz):
    g = math.tan(math.pi * hz / rate)
    return 1 + _pole_frames((1 - g) / (1 + g))


def _svf_frames(rate, hz, q, mode, gain_db=0):
    # Faust fi.svf applies the bilinear transform to s² + k*s + 1,
    # with gain-dependent frequency or damping for its shelving and bell modes.
    if mode in (2, 3, 5) and gain_db == 0:
        return 0
    g = math.tan(math.pi * hz / rate)
    amplitude = 10 ** (gain_db / 40)
    if mode == 2:
        g /= math.sqrt(amplitude)
    elif mode == 5:
        g *= math.sqrt(amplitude)
    k = 1 / (q * amplitude) if mode == 3 else 1 / q
    root = cmath.sqrt((k / 2) ** 2 - 1)
    analog = (-k / 2 + root, -k / 2 - root)
    # Budget each pole separately, including repeated or nearly coincident
    # poles whose cascade can ring longer than a single exponential.
    return 2 + sum(_pole_frames((1 + g * s) / (1 - g * s)) for s in analog)


def _butterworth_frames(rate, hz, order, damping=1):
    qs = (1 / (damping * 2 * math.cos((2*k + 1) * math.pi / (2*order)))
          for k in range(order // 2))
    return sum(_svf_frames(rate, hz, q, 1) for q in qs)


def _tonal_frames(kind, c, rate, lanes=None):
    if kind == "utility":
        frames = 2 * _one_pole_frames(rate, 5) if c.get("dc_filter") else 0
        if c.get("bass_mono"):
            frames += _one_pole_frames(rate, c["bass_hz"]) + _svf_frames(rate, c["bass_hz"], 1, 1)
        return frames
    if kind == "eq_three":
        order = 4 if c.get("steep") else 2
        crossovers = (c.get("low_hz", 250), c.get("high_hz", 2500))
        return 2 * sum(_butterworth_frames(rate, hz, order) for hz in crossovers)
    if kind == "redux":
        if not c.get("mix", 1):
            return 0
        hz = c.get("hz", 40000)
        periods = 2 if c.get("jitter", 0) else 1
        frames = 2 + periods*math.ceil(rate/hz) + _one_pole_frames(rate, 5)
        for enabled, cutoff in ((c.get("pre"), hz/2),
                                (c.get("post"), hz*0.5*2**c.get("post_offset",-2))):
            if enabled:
                frames += _butterworth_frames(rate, min(0.48*rate, cutoff), 16)
        return frames
    if kind in ("auto_filter", "auto_filter_sidechain"):
        if c.get("listen"):
            if not c.get("detector_eq"):
                return 0
            mode = c.get("detector_mode", 4)
            q = (.98, 2, .98)[mode] if mode < 3 else c.get("detector_q", .7071)
            return _svf_frames(rate, c.get("detector_hz", 800), q, (2, 3, 5, 6, 1, 1)[mode],
                               c.get("detector_db", 0))
        if not c.get("mix",1) or not c.get("output",1):
            return 0
        q = _auto_q(c.get("resonance", 0))
        hz = c.get("hz",1000)
        depth = 8*(abs(c.get("lfo",0)) + abs(c.get("env",0)))
        low, high = max(19.99,hz*2**-depth), min(0.475*rate,hz*2**depth)
        shape = c.get("shape",0)
        if shape == 6:
            feedback = 0.98*c.get("resonance",0)
            repeats = math.ceil(math.log(1e-6)/math.log(feedback)) if feedback else 1
            return repeats*(2+math.ceil(rate/low))
        if shape == 7:
            return 2+math.ceil(rate/low)
        if shape == 5:
            low = high = min(0.475*rate,20*1000**abs(c.get("dj",0)))
        stages = 8 if shape == 8 else 1+c.get("slope",0)
        coupling_hz = {2: 1.59, 3: 1.04}.get(c.get("circuit"))
        coupling = 2*_one_pole_frames(rate, coupling_hz) if coupling_hz else 0
        return coupling + stages*max(_svf_frames(rate,f,q,1) for f in (low,high))
    if kind == "channel_eq":
        low, mid, high = (c.get(key, 1) for key in ("low", "mid", "high"))
        frames = _one_pole_frames(rate, 80) if c.get("highpass") else 0
        frames += _svf_frames(rate, 201 - (low - 0.18) * 100 / 5.42, 0.606319, 2, 20 * math.log10(low))
        frames += _svf_frames(rate, c.get("hz", 1500), 0.5, 3, 20 * math.log10(mid))
        frames += _svf_frames(rate, 2900, 0.606319, 5, 20 * math.log10(high))
        hz = min(0.499 * rate, 22000 - 16183 * max(0, 1 - high))
        return frames + _svf_frames(rate, hz, 0.67, 6)
    banks = ("", "b") if c.get("channels") else ("",)
    ticks = 2 if kind == "eq8_os" else 1
    frames = max(_eq_bank_frames(c, ticks * rate, bank, lanes) for bank in banks)
    # The oversampled path also carries 32 native frames of interpolation history.
    return 32 + math.ceil(frames / ticks) if ticks == 2 else frames


def _eq_bank_frames(c, rate, bank, lanes):
    # Bound each stage independently. Combining settings across the whole
    # bank would grow exponentially with the number of automated bands.
    def limits(key, default):
        values = tuple(control_values(c, lanes, key, default))
        return {min(values), max(values)}

    def length(mode, hz, q, db, scale):
        if mode in (7, 8):
            return _butterworth_frames(rate, hz, 8, _eq_damping(q, _STEEP_Q))
        if mode in (2, 5):
            q = _eq_damping(q, _SHELF_Q)
        elif mode == 3 and c.get("adaptive_q"):
            q *= 1.12 ** (abs(db * scale) - 6)
        return _svf_frames(rate, hz, q, mode, db * scale)

    frames = 0
    for band, mode in eq8_source.bank_modes(c, bank):
        if not mode:
            continue
        modes = {int(v) or 8 for v in control_values(c, lanes, f"{bank}mode{band}")}
        settings = product(modes, limits(f"{bank}hz{band}", 1000), limits(f"{bank}q{band}", .7071),
                           limits(f"{bank}db{band}", 0), limits("scale", 1))
        frames += max(length(*args) for args in settings)
    return frames


def _audible_taps(feedback):
    """Count the initial tap and repeats within 80 dB of it."""
    return 1 + math.floor(math.log(1e-4) / math.log(feedback)) if feedback else 1


def _filter_delay_tail(c, rate, lanes, suffix):
    if not c.get("level", 1):
        return 0.0
    fb = c["feedback"]
    if not 0 <= fb <= 0.95:
        raise ValueError(f"filter_delay feedback={fb} outside DSP range")
    taps = _audible_taps(fb)
    frames = math.ceil(rate * c["milliseconds"] / 1000) + 5
    if c.get("filter_on"):
        def edges(key):
            values = [c[key], *(p[1] for p in lanes.get(key + suffix, ()))]
            return min(values), max(values)

        low, high = edges("hz")
        narrow, wide = edges("octaves")
        highpass = (max(10, low*2**(-wide/2)), max(10, high*2**(-narrow/2)))
        lowpass = (min(.49*rate, low*2**(narrow/2)), min(.49*rate, high*2**(wide/2)))
        frames += max(_svf_frames(rate, corner, 2**-0.5, 1) for corner in highpass)
        frames += max(_svf_frames(rate, corner, 2**-0.5, 6) for corner in lowpass)
    return taps * frames / rate


def _degree_note(root, mask, degree):
    intervals = [pc for pc in range(12) if int(mask) & (1 << pc)]
    octave, step = divmod(math.floor(degree), len(intervals))
    next_interval = intervals[step + 1] if step + 1 < len(intervals) else 12
    return 48 + root + 12*octave + intervals[step] + (degree % 1)*(next_interval - intervals[step])


def _resonators_tail(values, rate, tuning):
    if not any(values("wet", .5)):
        return 0.0
    root = min(values("scale_root"))
    masks = set(values("scale_mask"))
    scale_states = tuple(values("use_scale"))
    keys = tuple(values("note", 48))
    low, high = min(keys), max(keys)
    degree = min(values("note_degree"))
    root_tune = min(values("tune1")) / 100
    pitches = []
    for voice in range(1, 6):
        if not any(values(f"on{voice}")) or not any(values(f"gain{voice}", 1)):
            continue
        tune = root_tune + (min(values(f"tune{voice}")) / 100 if voice > 1 else 0)
        offsets = tuple(values(f"pitch{voice}")) if voice > 1 else (0,)
        if tuning:
            notes = tuning["pitches"]
            first = tuning["first"]
            start = max(0, min(len(notes) - 1, math.floor(low + min(offsets)) - first))
            end = max(0, min(len(notes) - 1, math.ceil(high + max(offsets)) - first))
            pitches.append(min(notes[start:end + 1]) + tune)
            continue
        if any(scale_states):
            steps = min(values(f"pitch_degree{voice}")) if voice > 1 else 0
            pitches.extend(_degree_note(root, mask, degree + steps) + tune for mask in masks if mask)
        if not all(scale_states) or 0 in masks:
            pitches.append(low + min(offsets) + tune)
    if not pitches:
        return 0.0
    minimum = 69 + 12 * math.log2(rate / (16384 * 440))
    key = min(109, max(minimum, min(pitches)))
    hz = midi_hz(key)
    decay = max(values("decay", 50)) / 100
    t60 = max(3.6 if constant else 2.77 * math.sqrt(233.0819 / hz)
              for constant in values("constant")) * decay**2 * (1 + 1.17 * math.exp(-decay / .093))
    prefilter = (_butterworth_frames(rate, min(values("filter_hz", 500)), 2) / rate
                 if any(values("filter_on")) else 0)
    damping = math.exp(2.65 + .045 * max(0, 54 - key))
    poles = sum(_pole_frames(1 - 2 / (1 + 2*samples)) for samples in (damping, .113*damping))
    # Two periods cover the read head and feedback delay. Budget 120 dB
    # of decay from the longest possible pole, including parameter lanes.
    return prefilter + 2 / hz + 2*t60 + (_one_pole_frames(rate, 297) + poles) / rate


def _echo_tail(values, beat, rate):
    if any(values("noise")) and any(values("noise_amount")):
        raise ValueError("Echo noise requires an explicit --tail")
    feedback = max(values("feedback"))
    if feedback >= 1:
        raise ValueError("Echo feedback at or above 100% requires an explicit --tail")

    def base_time(i):
        sync = set(values(f"sync{i}"))
        seconds = max(values(f"seconds{i}")) if 0 in sync else 0
        if 1 in sync:
            straight = 4 * 2**max(values(f"division{i}"))
            grids = (straight, straight*2/3, straight*1.5, max(values(f"sixteenths{i}"))/4)
            seconds = max(seconds, beat * max(grids[int(grid)] for grid in values(f"grid{i}")))
        return seconds

    # Linking shares the time before each head's independent offset.
    left = base_time(0)
    right = max(left if linked else base_time(1) for linked in set(values("linked")))
    left *= 1 + max(values("offset0"))
    right *= 1 + max(values("offset1"))
    cycle = left + right if 1 in values("mode") else max(left, right)
    depth = max(values("time_amount"))**3 * (4 if any(values("times_four")) else 1)
    if any(values("wobble")):
        depth += 2 * max(values("wobble_amount"))**3
    tail = cycle * 2**depth
    if any(values("filter_on")):
        # Allow five cycles of the slowest corner per pass. A cutoff at
        # .49 times the sample rate rings as slowly as one at .01.
        lowest = min(min(values("highpass_hz", 50)), min(values("lowpass_hz", 8000)))
        sweep = 2 ** (4 * max(values("filter_amount"))**3)
        tail += 5 / min(.01 * rate, max(20, lowest / sweep))
        # Each repeat passes through both resonant corners. Match the
        # small-signal gain bound and feedback limiter in echo.dsp.
        peak = .99 * math.prod(1 + 6.8 * max(values(key))**2 for key in ("highpass_res", "lowpass_res"))
        feedback = min(feedback * max(1, peak), max(.95, feedback))
    tail *= _audible_taps(feedback)
    if any(values("reverb")):
        # One plate continues to ring after the last repeat. Its two tanks
        # each apply the decay twice per traversal, including diffusion.
        retain = .995 * max(values("decay"))
        tail += 1.25 + (2.4 / -math.log(retain) if retain else 0)
    return tail + .002


def effect_latency(effect, rate):
    """Intrinsic processor latency in frames, for host delay compensation."""
    if not effect.get("enabled", True):
        return 0
    kind = effect["kind"]
    if kind == "redux" and not effect["controls"].get("eco"):
        return 60  # Two 30-frame sinc kernels, for capture and reconstruction.
    if kind == "saturator" and effect["controls"].get("hq"):
        return 16
    if kind.startswith("glue") and kind.endswith("_os"):
        return 32
    if kind == "erosion":
        return int(.002 * rate)
    if kind in DYNAMICS:
        return round(rate * effect["controls"].get("lookahead_ms", 0) / 1000)
    if kind == "limiter":
        c = effect["controls"]
        lookahead = int(.0015 * (2 ** c.get("lookahead", 0)) * rate + .5)
        return lookahead + 7 * (c.get("mode", 0) == 2)
    return _FIXED_LATENCY.get(kind, 0)


def effect_tail(effect, rate):
    kind = effect["kind"]
    if not effect.get("enabled", True):
        return 0.0
    c = effect.get("controls", {})
    lanes = effect.get("automation", {})
    values = partial(control_values, c, lanes)
    if lanes and kind in ("shifter", "shifter_midi", "flanger", "saturator", "overdrive", "redux"):
        # Evaluate ring-out at the most persistent setting of each control.
        c = c.copy()
        for key in lanes:
            if key in ("center_hz", "color_hz", "width", "hz", "safe_bass", "cutoff", "feedback_tone", "post_offset", "spread"):
                c[key] = min(values(key))
            elif key == "curve":
                if 7 in values(key):
                    c[key] = 7
            else:
                c[key] = max(values(key), key=abs)
    if kind in ("grain_delay", "echo"):
        if not any(values("active", 1)) or not any(values("wet", 1)):
            return 0.
        beat = c["beat_seconds"]
        if kind == "echo":
            return _echo_tail(values, beat, rate)
        sync = set(values("sync"))
        delay = max(values("milliseconds")) / 1000 if 0 in sync else 0
        if any(sync):
            grid = max(DELAY_SIXTEENTHS[int(v)] for v in values("division"))
            delay = max(delay, grid * beat/4 * (1+max(values("offset"))))
        shift = max(abs(1-2**(p/12)) for p in values("pitch")) + .001*max(values("random_pitch"))
        span = delay + max(values("spray_ms"))/1000 + shift/(2*min(values("frequency_hz")))
        return (span + 3/rate) * _audible_taps(max(values("feedback")))
    if kind in ("multiband", "multiband_sc"):
        return .25
    if kind == "corpus":
        return physical.ringout(max(values("decay")), c["shape"]) if any(values("wet")) else 0
    if kind == "erosion":
        if not any(values("active", 1)):
            return 0.0
        compensated = effect_latency(effect, rate)
        if any(values("amount", .2)):
            return (math.ceil(.004 * rate) + 2 - compensated) / rate
        return 2 / rate if .002 * rate != compensated else 0.0
    if kind in ("dynamic_tube", "dynamic_tube_hq"):
        if not any(values("wet", 1)):
            return 0.0
        release = max(values("release_ms", 35))
        return .5 + .016 * release if any(values("envelope")) else .5
    if kind == "drum_buss":
        boom = max(values("boom"))
        if boom and (any(values("wet", 1)) or any(values("audition"))):
            hz = min(values("boom_hz", 50))
            # Decay changes the output envelope, not the resonator poles.
            q = 1 / (1 / 67 + 2.18 * (1 - boom)**4.09)
            return max(.25, .2 + 17 * q / (math.pi * hz))
        return .25
    if kind in ("pedal", "pedal_hq", "amp", "cabinet"):
        return .55 if any(values("wet", 1)) else 0.0
    if kind == "resonators":
        return _resonators_tail(values, rate, effect.get("tuning"))
    if kind.startswith("glue"):
        frames = 31 if kind.endswith("_os") else 0
        if not any(values("listen")) or not any(values("detector_eq")):
            return frames / rate
        frequencies = tuple(values("detector_hz", 200))
        q = max(2, *values("detector_q", 2**-.5))
        db = max(map(abs, values("detector_db")))
        frames += max(_svf_frames(rate, hz, q, mode, gain) for hz in (min(frequencies), max(frequencies))
                      for mode in {1, 2, 3, 4, 5, 6} for gain in (-db, db))
        return frames / rate
    if kind == "overdrive":
        if not any(values("mix", 1)):
            return 0.0
        center = c.get("center_hz", 1000)
        edge = 2 ** (c.get("octaves", 2) / 2)
        band = sum(_svf_frames(rate, min(.49 * rate, hz), 2**-.5, 1)
                   for hz in (center / edge, center * edge))
        # The Dynamics detector modulates gain alone and cannot emit sound
        # after the audio filters have settled.
        color = sum(_one_pole_frames(rate, hz) for hz in (14.4, .007255 * rate))
        return (2 + band + color) / rate
    if kind == "saturator":
        if not any(values("mix", 1)):
            return 0.0
        frames = 2 * _one_pole_frames(rate, 7.02) if c.get("curve") == 7 else 0
        if c.get("dc"):
            frames += 2 * _one_pole_frames(rate, 28.07)
        for sign in (-1, 1):
            frames += _svf_frames(rate, 40, .1, 3, sign*c.get("base_db", 0))
            frames += _svf_frames(rate, c.get("color_hz", 1000), 2-1.7*c.get("width", .3),
                                  3, sign*c.get("depth_db", 0))
        if c.get("hq"):
            # Each of the two polyphase filters carries 18 frames of FIR
            # history and the same six stable poles.
            poles = (.079660, .217264, .473469, .726607, .889410, .889410)
            frames += 1 + 2 * (18 + sum(_pole_frames(p) for p in poles))
        return frames / rate
    if kind == "flanger":
        if not c["wet"] or not c["level"]:
            return 0.0
        mode = c.get("mode", 1)
        feedback = max(map(abs, values("feedback")))
        if not 0 <= feedback < 1:
            raise ValueError("Phaser-Flanger feedback requires an explicit --tail")
        taps = _audible_taps(feedback)
        if mode == 0:
            # Bound each all-pass stage at the low-frequency end of the sweep.
            amount = c.get("amount", 0)
            modulation = amount + abs(c.get("env_amount", 0)) * 2
            route = c.get("mod_blend", 0)
            cutoff = max(1, c.get("cutoff", 400) * 2 ** (-4 * (1 - route) * modulation))
            spread = c.get("spread", 0)
            base_q = 2 ** (1 - 4 * min(spread, 0.5)) * 0.2 ** max(0, 2 * spread - 1)
            excursion = 2 ** (4 * route * amount)
            high_cutoff = min(0.45 * rate, c.get("cutoff", 400) * 2 ** (4 * (1 - route) * modulation))
            frames = max(1, c.get("notch_count", 2)) * max(
                _svf_frames(rate, hz, q, 1)
                for hz in (min(cutoff, 0.45 * rate), high_cutoff)
                for q in (base_q / excursion, base_q * excursion)
            )
        else:
            stretch = 2 ** (0.5 * (c.get("amount", 0) + 2 * abs(c.get("env_amount", 0)))) if mode == 2 else 1
            frames = math.ceil(rate * c["seconds"] * stretch)
        frames = taps * (frames + 5) + _one_pole_frames(rate, c.get("safe_bass", 5))
        if c.get("warmth"):
            frames += _svf_frames(rate, 6758, 2**-0.5, 1) + 2 * _one_pole_frames(rate, 5)
        return frames / rate
    if kind in ("shifter", "shifter_midi"):
        if not c["wet"]:
            return 0.0
        mode = c.get("mode", 1)
        frames = math.ceil(c.get("delay_seconds", 0) * rate)
        frames += int(frames > 0)
        feedback = max(map(abs, values("feedback")))
        if mode == 0:
            frames += math.ceil(c.get("window", 0.08) * rate) + 2
            if kind == "shifter_midi" or c.get("pitch", 0) or c.get("lfo_amount", 0) or c.get("env_amount", 0):
                feedback *= 1.5  # Maximum sum of the overlapping parabolic read heads.
        elif mode == 1:
            # The slower quadrature branch has four two-sample feedback stages.
            coefficients = (0.265978, 0.665131, 0.884097, 0.982006)
            frames += 1 + 2 * sum(1 + _pole_frames(a) for a in coefficients)
            if feedback:
                if c.get("env_amount", 0):
                    raise ValueError("Shifter with envelope modulation and feedback requires an explicit --tail")
                if kind == "shifter_midi":
                    raise ValueError("Shifter with MIDI frequency and feedback requires an explicit --tail")
                hz = c.get("shift_hz", 0)
                minimum_hz = min(hz, hz + c.get("right_offset", 0)) - abs(c.get("lfo_amount", 0))
                feedback *= 10 ** (-0.001 * minimum_hz / 20)
        elif c.get("drive_db", 0):
            feedback *= 10 ** (c["drive_db"] / 20)
        if feedback and c.get("feedback_tone", 22000) < 22000:
            frames += _one_pole_frames(rate, min(c["feedback_tone"], .49 * rate))
        if feedback >= 1:
            raise ValueError("Shifter feedback may sustain indefinitely and requires an explicit --tail")
        repeats = _audible_taps(feedback)
        return repeats * frames / rate
    if kind in ("filter_delay", "filter_delay_multi"):
        def tap_tail(suffix):
            tap = {key.removesuffix(suffix): value for key, value in c.items() if key.endswith(suffix)}
            for key in ("level", "feedback", "milliseconds"):
                if points := lanes.get(key + suffix):
                    tap[key] = max(tap[key], *(point[1] for point in points))
            if tap.get("sync_division"):
                duration = max(tap["sync_division"], *(point[1] for point in lanes.get("sync_division" + suffix, ())), 0)
                offset = max(tap["sync_offset"], *(point[1] for point in lanes.get("sync_offset" + suffix, ())), -.5)
                tap["milliseconds"] = max(tap["milliseconds"], min(5000, duration * (1 + offset)))
            return _filter_delay_tail(tap, rate, lanes, suffix) if tap.get("level", not suffix) else 0

        suffixes = ("",) if kind == "filter_delay" else ("_1", "_2", "_3")
        return max(tap_tail(suffix) for suffix in suffixes)
    if kind in {"eq8_os", "eq8", "eq_three", "auto_filter", "auto_filter_sidechain", "channel_eq", "redux", "utility"}:
        if kind == "utility":
            c = dict(c, bass_mono=any(values("bass_mono")), dc_filter=any(values("dc_filter")),
                     bass_hz=min(values("bass_hz", 120)))
        elif kind.startswith("auto_filter"):
            c = dict(c, mix=max(values("mix", 1)), output=max(values("output", 1)),
                     slope=max(values("slope")), lfo=max(values("lfo")), env=max(map(abs, values("env"))))
        extrema = {}
        if kind in {"channel_eq", "auto_filter", "auto_filter_sidechain", "eq_three"}:
            for key in lanes:
                if key in {"hz", "resonance", "low", "mid", "high", "highpass", "steep", "low_hz", "high_hz"}:
                    extrema[key] = {min(values(key)), max(values(key))}
        return max(_tonal_frames(kind, c | dict(zip(extrema, settings)), rate, lanes)
                   for settings in product(*extrema.values())) / rate
    if kind not in {"delay", "chorus_ensemble", "reverb"} or not any(values("wet")):
        return 0.0
    if kind == "delay":
        if any(values("freeze")):
            raise ValueError("Delay Freeze requires an explicit --tail to cover the held audio")
        feedback = max(values("feedback"))
        seconds = max(*values("seconds"), *values("seconds_right"))
        for suffix in ("", "_right"):
            clock = "sync_division" + ("" if c.get("sync_linked") else suffix)
            duration = max(values(clock)) * (1 + max(values("sync_offset"+suffix)))
            seconds = max(seconds, min(5, duration/1000))
        if not 0 <= feedback <= 0.95 or not 0.001 <= seconds <= 5:
            raise ValueError(f"delay feedback={feedback}, seconds={seconds} outside DSP range")
        time_depth = max(values("time_amount"))**3
        frames = math.ceil(min(5, seconds * 2**time_depth) * rate)
        if any(values("filter_on")):
            width = max(values("filter_width", 9))
            depth = max(values("filter_amount"))
            low_center = min(values("filter_hz", 1000)) * 2 ** (-2 * depth)
            high_center = max(values("filter_hz", 1000)) * 2 ** (2 * depth)
            for mode, shift, low, high in ((1, -width/2, 50, .49 * rate),
                                           (6, width/2, 0, min(.49 * rate, 18000))):
                frames += max(_svf_frames(rate, min(high, max(low, center * 2 ** shift)), 2**-0.5, mode)
                              for center in (low_center, high_center))
        transition = 0
        if any(key.startswith(("seconds", "sync_")) for key in lanes):
            transition = max((1.4, .05, 0)[int(mode)] for mode in values("transition"))
        if any(values("ping_pong")):
            frames *= 2
        return (_audible_taps(feedback) * frames + 1) / rate + transition
    if kind == "chorus_ensemble":
        depth_squared = max(values("amount")) ** 2
        delays = (
            0.0035 * (1 + depth_squared),
            0.0136 + 0.00333 * depth_squared,
            max(1 / rate, 0.04362 * depth_squared),
        )
        seconds = max(delays[int(mode)] for mode in values("mode"))
        feedback = max(map(abs, values("feedback")))
        if not 0 <= feedback < 1:
            raise ValueError("Chorus-Ensemble feedback requires an explicit --tail")
        taps = _audible_taps(feedback)
        frames = taps * (math.ceil(seconds * rate) + 3)
        if any(values("warmth")):
            frames += math.ceil(math.log(1e4) * rate / (2 * math.pi * 5))
        return frames / rate

    if c.get("freeze") and c.get("freeze_cut") and not lanes:
        return 0.0
    if c.get("freeze"):
        raise ValueError("Reverb Freeze requires an explicit --tail")
    if "freeze" in lanes:
        raise ValueError("automated Reverb Freeze requires an explicit --tail")
    scale = (max(values("room_size", 3)) / 3) ** (1 / 3)
    # The longest reflection and diffusion paths fit within 100 ms per unit of scale.
    geometry = .1 * max(1, scale)
    return max(values("predelay")) + geometry + max(values("decay")) * 80 / 60
