"""Glue Compressor schema, dynamics, and synchronized monitor checks."""

import unittest

import numpy as np

from ableton2dawdreamer.glue import parse_effect
from tests.live_set_xml import saved_device
from tests.test_effects import process


def saved_glue(**changes):
    controls = {
        "On": "true", "Threshold": "-20", "Range": "70", "Makeup": "0", "Attack": "2",
        "Ratio": "1", "Release": "2", "DryWet": "1", "PeakClipIn": "false",
        "Oversample": "false", "SideChainListen": "false",
        "SideChain/OnOff": "false", "SideChain/RoutedInput/Volume": "1",
        "SideChain/RoutedInput/Routable/Target": "AudioIn/None", "SideChain/DryWet": "1",
        "SideChainEq/On": "false", "SideChainEq/Mode": "5", "SideChainEq/Freq": "200",
        "SideChainEq/Q": ".70710678", "SideChainEq/Gain": "0",
    }
    return saved_device("GlueCompressor", controls | changes)


class GlueTests(unittest.TestCase):
    def test_saved_detector_route_is_armed_when_automation_enables_it(self):
        route = "SideChain/RoutedInput/Routable/Target"
        dev = saved_glue(Oversample="true", **{route: "AudioIn/Track.12/TrackOut"})
        self.assertEqual(parse_effect(dev, 120)["kind"], "glue_os")
        effect = parse_effect(dev, 120, automation={"detector_external": [[0, 0], [1, 1]]})
        self.assertEqual(effect["kind"], "glue_sc_os")
        self.assertEqual(effect["sidechain"], {"track": "MidiTrack12", "tap": "PostMixerOut"})
        with self.assertRaisesRegex(ValueError, "GlueCompressor/Ratio"):
            parse_effect(saved_glue(Ratio="3"), 120)

    def test_auto_release_measured_landmarks(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                time = np.arange(4 * rate) / rate
                amplitude = np.select(
                    [time < t for t in (.11, .24, .37, .50, .63, .76, .89, 1.02, 1.15, 1.35, 1.85)],
                    (0, .026, .061, .081, .10, .127, .199, .316, .53, .055, .68), default=.042)
                channel = amplitude * np.sin(2 * np.pi * 500 * time)
                audio = np.column_stack((channel, channel))
                actual = process("glue", audio, rate, threshold_db=-20, attack=2, release=6)
                for instant, measured in ((1.98, -7.92), (2.18, -7.45), (2.62, -6.83), (3.62, -5.61)):
                    window = abs(time - instant) < .007
                    ratio = np.linalg.norm(actual[window, 0]) / np.linalg.norm(channel[window])
                    self.assertAlmostEqual(20 * np.log10(ratio), measured, delta=.25)

    def test_narrow_auto_range(self):
        # Live 12.4.17, 500 Hz, 2 seconds per step. Measure reduction after makeup.
        rate = 48000
        levels = np.repeat([.012, .025, .05, .1, .2, .4, .8], 2*rate)
        source = levels*np.sin(2*np.pi*500*np.arange(len(levels))/rate)
        audio = np.column_stack((source, source))
        for limit, measured in ((2.5, [.06, .20, .48, .87, 1.15, 1.30, 1.37]),
                                (4, [.16, .40, .84, 1.48, 2.04, 2.34, 2.49])):
            actual = process("glue_os", audio, rate, threshold_db=-18, range_db=limit, ratio=0,
                             attack=6, release=6, detector_eq=1, detector_mode=5, detector_hz=100)
            def rms(x):
                return np.sqrt(np.mean(x.reshape(-1, 2*rate)[:, 80000:92000]**2, axis=1))
            np.testing.assert_allclose(20*np.log10(rms(source)/rms(actual[:, 0])), measured, atol=.2)

    def test_native_and_oversampled_clip_after_parallel_mix(self):
        for rate in (44100, 48000):
            for kind, latency in (("glue", 0), ("glue_os", 32)):
                with self.subTest(rate=rate, kind=kind):
                    audio = np.full((512, 2), [.75, -.25], dtype=np.float32)
                    actual = process(kind, audio, rate, range_db=0, soft_clip=1, makeup_db=12, wet=.5)
                    left, right = actual[256 + latency]
                    self.assertAlmostEqual(left, .944060876, delta=3e-5)
                    self.assertAlmostEqual(right, -.25 * (1 + 10**.6) / 2, delta=3e-5)

    def test_listen_external_switch_and_device_bypass_ramps(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                event = 100
                time = 2 * event / rate
                x = np.full((320, 2), [.13, -.08], dtype=np.float32)
                key = np.full_like(x, [.30, .20])
                for field, seconds, curve in (
                    ("detector_external", .0015, lambda t: t*t*(3-2*t)),
                    ("active", .001, lambda t: .5-.5*np.cos(np.pi*t)),
                ):
                    reverse = field == "active"
                    lane = {field: [[0, int(reverse)], [time, int(not reverse)]]}
                    actual = process("glue_sc", x, rate, sidechain=key, lanes=lane, listen=1,
                                     detector_external=int(reverse))
                    pos = np.clip((np.arange(len(x)) - event) / round(seconds * rate), 0, 1)
                    fade = curve(pos)[:, None]
                    if reverse:
                        fade = 1 - fade
                    np.testing.assert_allclose(actual, (1-fade)*x + fade*key, atol=.003)
