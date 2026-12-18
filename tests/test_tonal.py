"""Tonal and nonlinear DSP checks with known excitation and expected responses."""

import unittest

import numpy as np

from ableton2dawdreamer.runtime.tails import effect_latency, effect_tail
from tests.test_effects import RATES, impulse, process


class TonalTests(unittest.TestCase):
    def test_filter_selectivity(self):
        rate = 48000
        time = np.arange(rate) / rate
        dry = np.column_stack([np.sin(2 * np.pi * hz * time) for hz in (100, 8000)])
        for kind, controls, low, high in (
            ("auto_filter", dict(hz=1000), 1, .03),
            ("eq8", dict(mode1=1, hz1=1000, q1=.707), 0, 1),
            ("eq_three", dict(low_on=1, mid_on=0, high_on=0), 1, 0),
            ("channel_eq", dict(highpass=1), .8, 1),
        ):
            with self.subTest(kind=kind):
                wet = process(kind, dry, rate, **controls)
                ratio = np.linalg.norm(wet[rate // 2:], axis=0) / np.linalg.norm(dry[rate // 2:], axis=0)
                np.testing.assert_allclose(ratio, [low, high], atol=.08)

    def test_prd_high_pass_tail_at_maximum_resonance(self):
        controls = dict(circuit=3, hz=200, resonance=1, shape=1, slope=1, drive=0)
        for rate in RATES:
            tail = effect_tail(dict(kind="auto_filter", controls=controls), rate)
            audio = process("auto_filter", impulse(rate, .04, .04, tail + .5), rate, **controls)
            self.assertGreater(np.max(np.abs(audio)), .01)
            self.assertLess(np.max(np.abs(audio[round(rate * tail):])), 1e-6)

    def test_utility_channel_swap_and_mid(self):
        dry = np.array([[.2, -.6], [-.4, .1]], dtype=np.float32)
        swapped = process("utility", dry, 48000, input_mode=3, level=.5)
        np.testing.assert_allclose(swapped, .5 * dry[:, ::-1], atol=1e-7)
        mono = process("utility", dry, 48000, mono=1)
        np.testing.assert_allclose(mono, np.repeat(dry.mean(axis=1, keepdims=True), 2, axis=1),
                                   atol=1e-7)

    def test_redux_rounds_to_bit_depth_and_holds_samples(self):
        rate = 48000
        dry = np.tile([.3, -.3], (480, 1))
        wet = process("redux", dry, rate, hz=4000, bits=3, eco=1)
        start = np.flatnonzero(abs(wet[:, 0]) > .01)[0]
        self.assertLess(start, 12)
        # Allow the DC blocker's small loss on the first quantized sample.
        np.testing.assert_allclose(wet[start], [.25, -.25], atol=1e-4)

        # The built-in 5 Hz DC blocker decays within each held step.
        ramp = np.repeat(np.linspace(-1, 1, 480)[:, None], 2, axis=1)
        wet = process("redux", ramp, rate, hz=4000, bits=16, eco=1)
        changes = np.flatnonzero(abs(np.diff(wet[:, 0])) > .02)
        self.assertGreater(len(changes), 30)
        np.testing.assert_array_equal(np.diff(changes[1:]), 12)

    def test_redux_fractional_capture_and_rate_sweep(self):
        for rate in RATES:
            t = np.arange(rate) / rate
            tone = .14*np.column_stack((np.sin(2*np.pi*400*t), np.cos(2*np.pi*1600*t)))
            wet = process("redux", tone, rate, hz=16000, bits=3)
            # At three bits a small capture-time error changes which peaks round to zero.
            rms = np.sqrt(np.mean(wet[rate//4:3*rate//4]**2, axis=0))
            np.testing.assert_allclose(rms, [.13606 if rate == 44100 else .12410, .1073], atol=.0003)
            noise = np.random.default_rng(3).uniform(-.4, .4, (2*rate, 2))
            wet = process("redux", noise, rate, bits=13, lanes={"hz": [[0, 120], [.5, 120], [6.5, 7500]]})
            # Measure the acquisition clock in the step energy, as in the Live sweep.
            mid = round(1.75*rate) + effect_latency(dict(kind="redux", controls={}), rate)
            energy = (np.diff(wet[mid-800:mid+801], axis=0)**2).sum(axis=1)
            spectrum = abs(np.fft.rfft(energy*np.hanning(len(energy)), rate))
            self.assertAlmostEqual(120+np.argmax(spectrum[120:]), 1677, delta=12)

    def test_saturator_hard_clip_and_oversampled_dry_latency(self):
        for rate in RATES:
            dry = impulse(rate, 1.5, -2)
            wet = process("saturator", dry, rate, curve=6)
            np.testing.assert_allclose(wet[0], [1, -1], atol=1e-6)
            controls = dict(hq=1, mix=0)
            wet = process("saturator", dry, rate, **controls)
            latency = effect_latency(dict(kind="saturator", controls=controls), rate)
            np.testing.assert_array_equal(wet[latency:], dry[:-latency])
            np.testing.assert_array_equal(wet[:latency], 0)

    def test_overdrive_band_rejects_out_of_band_tone(self):
        rate = 48000
        time = np.arange(rate) / rate
        dry = .04 * np.column_stack([np.sin(2 * np.pi * hz * time) for hz in (1000, 100)])
        wet = process("overdrive", dry, rate, center_hz=1000, octaves=2)
        in_band, out_of_band = np.linalg.norm(wet[rate // 2:], axis=0)
        self.assertGreater(in_band, 10 * out_of_band)
        self.assertGreater(in_band, .01)
