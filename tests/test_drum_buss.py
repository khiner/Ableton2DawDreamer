"""Drum Buss signal paths and controls measured against Live."""

import unittest

import numpy as np

from ableton2dawdreamer.drum_buss import parse_effect
from tests.live_set_xml import saved_device
from tests.test_effects import RATES, process


class DrumBussTests(unittest.TestCase):
    def test_saved_note_frequency_and_bounds(self):
        device = saved_device("DrumBuss", {
            "On": "true", "EnableCompression": "false", "DriveAmount": ".47", "DriveType": "2",
            "CrunchAmount": ".61", "DampingFrequency": "500", "TransientShaping": "-.7",
            "BoomFrequency": "48.9996033", "BoomAmount": ".84", "BoomDecay": "1", "BoomAudition": "true",
            "InputTrim": ".0003162277571", "OutputGain": "1.41253757", "DryWet": "0",
        })
        effect = parse_effect(device, 120)
        self.assertEqual(effect["kind"], "drum_buss")
        controls = effect["controls"]
        self.assertEqual((controls["drive_type"], controls["audition"], controls["wet"]), (2, 1, 0))
        self.assertEqual(controls["boom_hz"], 48.9996033)
        device.find("BoomFrequency").set("Value", "29")
        with self.assertRaisesRegex(ValueError, "BoomFrequency"):
            parse_effect(device, 120)

    def test_zero_mix_preserves_dry_level_and_audition_overrides_it(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                source = np.zeros((round(.2 * rate), 2), dtype=np.float32)
                source[0] = (.3, -.2)
                controls = dict(boom=1, boom_hz=30, trim=.31, gain=.49, wet=0)
                dry = process("drum_buss", source, rate, **controls)
                bypass = process("drum_buss", source, rate, active=0, **controls)
                audition = process("drum_buss", source, rate, audition=1, **controls)
                np.testing.assert_array_equal(bypass, source)
                np.testing.assert_allclose(np.linalg.norm(dry, axis=0), (.3, .2), atol=8e-6)
                self.assertGreater(np.linalg.norm(dry - source), .1)
                self.assertGreater(np.max(abs(audition[-rate // 20:])), 1e-4)

    def test_extreme_low_boom_pitch_and_decay(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                time = np.arange(3 * rate) / rate
                source = np.zeros((len(time), 2), dtype=np.float32)
                span = round(.15 * rate)
                source[:span, 0] = .018 * np.hanning(span) * np.sin(2 * np.pi * 30 * time[:span])
                result = process("drum_buss", source, rate, drive=0, damp_hz=20000,
                                 boom=1, boom_hz=30, decay=1, audition=1)
                self.assertEqual(np.count_nonzero(result[:, 1]), 0)
                y = result[rate:, 0]
                edges = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
                self.assertAlmostEqual(rate / np.mean(np.diff(edges)), 30, delta=.02)
                level = [np.linalg.norm(result[k * rate:(k + 1) * rate, 0]) for k in (1, 2)]
                slope = 20 * np.log10(level[1] / level[0])
                self.assertAlmostEqual(slope, -12.22, delta=.12)

    def test_drive_modes_have_distinct_low_signal_gain(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                time = np.arange(rate // 5) / rate
                channel = .013 * np.sin(2 * np.pi * 120 * time)
                source = np.column_stack((channel, channel))
                level = [np.linalg.norm(process("drum_buss", source, rate, drive=.35, drive_type=mode,
                                               trim=.5011872, damp_hz=20000)[rate // 10:])
                         for mode in range(3)]
                delta = 20 * np.log10(np.array(level) / level[0])
                np.testing.assert_allclose(delta[1:], (1.6, 3.56), atol=.9)

    def test_hard_drive_boom_phase(self):
        # Rising zero crossings in Live as a pitched kick leaves saturation.
        for rate in RATES:
            t = np.arange(round(.23*rate))/rate
            u = np.maximum(t-.093, 0)
            amp = .75*np.exp(-u/.071)*(t >= .093)
            kick = amp*np.sin(2*np.pi*(63*u + 2*(1-np.exp(-33*u))))
            tick = .19*amp*np.sin(2*np.pi*874*u)*np.exp(-120*u)
            source = np.column_stack((kick+tick, .66*kick-.54*tick))
            y = process("drum_buss", source, rate, drive_type=2, drive=.72, trim=.43,
                        damp_hz=20000, boom=.61, decay=.42, boom_hz=50)[:, 0]
            ms = 1000*(1 + np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0)))/rate
            np.testing.assert_allclose(ms[ms > 120], [125.17, 136.78, 149.55, 163.29,
                                       177.82, 192.91, 208.42, 224.23], atol=.25)

    def test_medium_drive_with_compression(self):
        # Steady levels from Live, below and above the compression threshold.
        for rate in RATES:
            t = np.arange(rate) / rate
            tones = np.column_stack((np.sin(2*np.pi*950*t), .5*np.sin(2*np.pi*200*t)))
            source = tones * np.where(t < .5, .07, .4)[:, None]
            y = process("drum_buss", source, rate, comp=1, drive_type=1, drive=.46,
                        trim=.35, damp_hz=20000)
            steady = y.reshape(2, rate//2, 2)[:, -rate//10:]
            np.testing.assert_allclose(20*np.log10(steady.std(axis=1)),
                                       [[-14.17, -17], [-7.23, -6.07]], atol=.55)
