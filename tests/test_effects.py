"""Analytic effect checks on short stereo signals and two saved Live arrangements."""

import unittest

import dawdreamer as daw
import numpy as np

from ableton2dawdreamer.runtime.render import make_effect
from ableton2dawdreamer.runtime.tails import effect_latency, effect_tail
from tests import FIXTURES
from tests.audio_compare import render as compare_live

RATES = (44100, 48000)


def process(kind, audio, sample_rate, *, sidechain=None, lanes=None, **controls):
    engine = daw.RenderEngine(sample_rate, 1 if lanes else 128)
    inputs = {"input": audio}
    if sidechain is not None:
        inputs["key"] = sidechain
    graph = [(engine.make_playback_processor(name, np.ascontiguousarray(data.T, dtype=np.float32)), [])
             for name, data in inputs.items()]
    effect = make_effect(engine, "effect", kind, len(inputs), controls, lanes, rate=sample_rate, tempo=120)
    graph.append((effect, list(inputs)))
    if not engine.load_graph(graph) or not engine.render((len(audio) + 1) / sample_rate):
        raise AssertionError(f"{kind} render failed")
    result = engine.get_audio().T[:len(audio)]
    if result.shape != (len(audio), 2) or not np.isfinite(result).all():
        raise AssertionError(f"{kind} did not produce finite stereo audio")
    return result


def impulse(rate, left=1, right=0, seconds=1):
    audio = np.zeros((round(rate * seconds), 2), dtype=np.float32)
    audio[0] = [left, right]
    return audio


class EffectTests(unittest.TestCase):
    def test_delay_repeat_and_ping_pong(self):
        controls = dict(seconds=.1, seconds_right=.2, feedback=.5, wet=1)
        for rate in RATES:
            dry = impulse(rate, 1, .5)
            stereo = process("delay", dry, rate, **controls)
            np.testing.assert_allclose(stereo[rate // 10], [1, 0], atol=1e-6)
            np.testing.assert_allclose(stereo[rate // 5], [.5, .5], atol=1e-6)
            ping = process("delay", dry, rate, ping_pong=1, **controls)
            np.testing.assert_allclose(ping[rate // 10], [1.5 / np.sqrt(2), 0], atol=1e-6)
            np.testing.assert_allclose(ping[3 * rate // 10], [0, 1.5 / np.sqrt(2)], atol=1e-6)

    def test_filter_delay_taps(self):
        controls = dict(milliseconds_1=50, milliseconds_3=150, pan_1=-1, pan_3=1,
                        level_1=.5, level_3=1, feedback_1=.25)
        for rate in RATES:
            audio = process("filter_delay_multi", impulse(rate, .8, .2), rate, **controls)
            for time, feedback_frames, expected in (
                (.05, 0, [.4, 0]), (.1, 1, [-.1, 0]), (.15, 0, [0, .2]), (.15, 2, [.025, 0]),
            ):
                np.testing.assert_allclose(audio[round(time * rate) + feedback_frames],
                                           expected, atol=5e-5)
            # Fractional interpolation can distribute an echo across neighboring samples.
            self.assertLess(np.max(np.abs(audio[:rate // 20 - 4])), 1e-6)

    def test_limiter_lookahead_and_ceiling(self):
        controls = dict(ceiling_db=-6, lookahead=1)
        effect = dict(kind="limiter", controls=controls)
        for rate in RATES:
            audio = impulse(rate, .1, -.2)
            audio[rate // 2] = [2, -1]
            wet = process("limiter", audio, rate, **controls)
            delay = effect_latency(effect, rate)
            self.assertEqual(np.flatnonzero(np.abs(wet[:, 0]) > 1e-7)[0], delay)
            np.testing.assert_allclose(wet[delay], audio[0], atol=1e-6)
            np.testing.assert_allclose(wet[rate // 2 + delay], np.array([1, -.5]) * 10**-.3,
                                       atol=1e-5)

    def test_compressor_and_gate_plateaus(self):
        for rate in RATES:
            dry = np.empty((rate, 2), dtype=np.float32)
            dry[:rate // 2] = [.1, -.05]
            dry[rate // 2:] = [.8, -.8]
            compressed = process("compressor", dry, rate, threshold=.2, ratio=2)
            gated = process("gate", dry, rate, threshold=.2)
            np.testing.assert_allclose(compressed[rate // 3], dry[0], atol=1e-6)
            np.testing.assert_allclose(compressed[-1], [.4, -.4], atol=1e-5)
            np.testing.assert_allclose(gated[rate // 3], 0, atol=1e-6)
            np.testing.assert_allclose(gated[-1], dry[-1], atol=1e-5)

    def test_modulated_impulse_preserves_a_causal_wet_signal(self):
        for kind, controls in (
            ("chorus_ensemble", dict(amount=.7, mode=1)),
            ("reverb", dict(predelay=.02, decay=.6)),
        ):
            with self.subTest(kind=kind):
                dry = impulse(48000, .4, -.1)
                wet = process(kind, dry, 48000, wet=1, **controls)
                self.assertLess(np.abs(wet[0]).max(), 1e-6)
                self.assertGreater(np.abs(wet[1:]).max(), .001)
                self.assertLess(np.abs(wet[-480:]).max(), .001)

    def test_chorus_tail_covers_automated_mode_depth_and_warmth(self):
        initial = dict(wet=0, mode=0, amount=0, warmth=0)
        final = dict(wet=1, mode=2, amount=1, warmth=.5)
        lanes = {key: [[0, start], [1, final[key]]] for key, start in initial.items()}
        for rate in RATES:
            moving = effect_tail(dict(kind="chorus_ensemble", controls=initial, automation=lanes), rate)
            self.assertEqual(moving, effect_tail(dict(kind="chorus_ensemble", controls=final), rate))
            self.assertGreater(moving, .3)

    def test_flanger_has_direct_and_delayed_components(self):
        rate = 48000
        dry = impulse(rate, .4, -.1)
        wet = process("flanger", dry, rate, wet=1, mode=1, amount=.4)
        self.assertGreater(np.abs(wet[0]).max(), .1)
        self.assertGreater(np.abs(wet[48:96]).max(), .15)
        self.assertLess(np.abs(wet[-480:]).max(), .001)

    def test_reverb_reflections_and_decay(self):
        for rate in RATES:
            x = impulse(rate, .3, -.3)
            start = rate//8
            x[start, 0] = .3
            y = process("reverb", x, rate, predelay=.0025, decay=1.2, wet=1)
            self.assertLess(np.max(np.abs(y[:start])), 1e-7)
            room = y[start:]
            peaks = np.argmax(np.abs(room[:int(.007*rate)]), axis=0)
            # Live 12.4.17, Spin and Chorus off, predelay 2.5 ms. The first
            # right reflection peaks at frame 128 at 48 kHz and 118 at 44.1.
            self.assertAlmostEqual(peaks[1], 128*rate/48000, delta=1)
            self.assertEqual(peaks[0] - peaks[1], 157 if rate == 44100 else 170)
            left, right = room[peaks[1]]
            self.assertAlmostEqual(left / right, .132, delta=.005)
            energy = np.cumsum((room**2).sum(axis=1))
            self.assertAlmostEqual(np.searchsorted(energy, .99*energy[-1])/rate, .389, delta=.035)

    def test_reverb_diffuse_level_and_arrival(self):
        rate = 48000
        source = impulse(rate, seconds=3)
        for size, level_db, median_ms in ((3, -5.38, 153), (36, -9.17, 174), (250, -10.68, 211)):
            room = process("reverb", source, rate, wet=1, predelay=.0025, decay=2.5, room_size=size,
                           density=.4, diffusion=.6, spacing=.5, early_gain=10**(-1/20), diffuse_gain=10**(-2/20))
            energy = np.cumsum(np.sum(room.astype(float)**2, axis=1))
            self.assertAlmostEqual(10*np.log10(energy[-1]), level_db, delta=.4)
            self.assertAlmostEqual(np.searchsorted(energy, .5*energy[-1])/48, median_ms, delta=16)

    def test_reverb_input_filter_and_spin(self):
        rate = 48000
        src = impulse(rate, seconds=1.6)
        src[rate, 0] = 1
        dry = dict(wet=1, predelay=.0025, decay=.45, diffuse_gain=.03)
        plain = process("reverb", src, rate, **dry)
        filtered = process("reverb", src, rate, high_cut=1, filter_hz=1000, filter_width=2, **dry)
        # A high-pass with Q=.35 is about -9.1 dB at its 500 Hz corner.
        a, b = (np.fft.rfft(room[:rate, 1])[500] for room in (plain, filtered))
        self.assertAlmostEqual(20*np.log10(abs(b/a)), -9.1, delta=.3)
        spinning = process("reverb", src, rate, spin_hz=.253553, spin_depth=3, **dry)
        shifts = []
        for start in (0, rate):
            peaks = np.argmax(abs(spinning[start:start+340]), axis=0)
            shifts.append(peaks - [298, 128])
        # Left and right paths have different excursions and phases.
        self.assertGreater(shifts[0][0], shifts[0][1]+3)
        self.assertLess(shifts[1][0], shifts[0][0]-3)

    def test_freeze_tail_and_cut(self):
        for kind, controls in (
            ("delay", dict(wet=1, seconds=.1, seconds_right=.1, feedback=.4)),
            ("reverb", dict(wet=1, room_size=24, predelay=.01, decay=.6)),
        ):
            with self.subTest(kind=kind):
                effect = dict(kind=kind, controls=dict(controls, freeze=1))
                with self.assertRaisesRegex(ValueError, "explicit --tail"):
                    effect_tail(effect, 48000)
                effect["controls"]["freeze"] = 0
                effect["automation"] = {"freeze": [[0, 0], [1, 1], [2, 0]]}
                with self.assertRaisesRegex(ValueError, "explicit --tail"):
                    effect_tail(effect, 48000)
        dry = impulse(48000, .4, .2, seconds=.3)
        frozen = process("reverb", dry, 48000, wet=1, freeze=1, freeze_cut=1)
        np.testing.assert_allclose(frozen, 0, atol=1e-7)

    def test_auto_pan_and_ring_modulation(self):
        for rate in RATES:
            time = np.arange(rate) / rate
            dry = np.full((rate, 2), .25, dtype=np.float32)
            pan = process("auto_pan", dry, rate, rate=2, amount=1, phase=180)
            np.testing.assert_allclose(np.sum(pan[rate // 20:]**2, axis=1), .125, atol=2e-6)
            self.assertGreater(np.ptp(pan[:, 0]), .3)

            dry[:] = np.sin(2 * np.pi * 400 * time)[:, None]
            ring = process("shifter", dry, rate, mode=2, shift_hz=100, wet=1)
            spectrum = abs(np.fft.rfft(ring[:, 0])) / (rate / 2)
            np.testing.assert_allclose(spectrum[[300, 500]], [.5, .5], atol=1e-4)
            self.assertLess(spectrum[400], 1e-4)

    def test_live_arrangement_transients_and_detector_routing(self):
        for name, residual, level in (
            ("Muted Detector", .00004, .001),
            ("Three Tap Automation", .0005, .003),
        ):
            for rate in RATES:
                with self.subTest(name=name, rate=rate):
                    fixture = FIXTURES / "sets" / (name + ".als")
                    reference = FIXTURES / "audio" / str(rate) / (name + ".aif")
                    report = compare_live(fixture, reference, 0)
                    self.assertEqual(report["rate"], rate)
                    for channel in report["channels"]:
                        self.assertLess(channel["residual_rms"], residual)
                        self.assertAlmostEqual(channel["render_rms"] / channel["reference_rms"],
                                               1, delta=level)
