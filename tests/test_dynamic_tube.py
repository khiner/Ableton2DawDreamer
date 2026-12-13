"""Dynamic Tube saved controls and measured circuit behavior."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.dynamic_tube import AUTOMATION, parse_effect
from ableton2dawdreamer.runtime.render import render
from tests.live_set_xml import saved_device
from tests.test_device_routing import audio_track
from tests.test_mix_stems import strip
from tests.test_effects import RATES, process


def saved_tube(**changes):
    settings = dict(On=True, Type=2, PreDrive=4.3, PostDrive=-5.1, Bias=.59, AutoBias=-1.7,
                    AutoBiasAttack=9.3, AutoBiasRelease=620, Tone=.41, DryWet=.63)
    oversampling = changes.pop("Oversampling", 1)
    return saved_device("Tube", settings | changes, manual=True, Oversampling=oversampling)


class DynamicTubeTests(unittest.TestCase):
    def test_saved_profiles_and_bounds(self):
        self.assertEqual(parse_effect(saved_tube(), 120), {
            "kind": "dynamic_tube_hq",
            "controls": dict(active=1, mode=2, drive_db=4.3, output_db=-5.1, bias=.59,
                             envelope=-1.7, attack_ms=9.3, release_ms=620, tone=.41, wet=.63),
        })
        self.assertEqual(parse_effect(saved_tube(Oversampling=0), 120)["kind"], "dynamic_tube")
        self.assertEqual(AUTOMATION["Type"], ("mode", "EnumEvent"))
        self.assertEqual(AUTOMATION["On"], ("active", "BoolEvent"))
        for name, value in (("Oversampling", 2), ("AutoBias", -3.1), ("AutoBiasRelease", 1501)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Tube/" + name):
                parse_effect(saved_tube(**{name: value}), 120)

    def test_standard_clipping_modes_and_hq_dry(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                t = np.arange(rate//4) / rate
                tone = .11*np.sin(2*np.pi*250*t)
                audio = np.column_stack((tone, -tone)).astype(np.float32)
                dry = process("dynamic_tube_hq", audio, rate, wet=0, output_db=15)
                np.testing.assert_array_equal(dry[4:], audio[:-4])
                for mode, fundamental, second_db in ((0, .055, -11.9), (1, .0577, -19.6), (2, .055, -25.2)):
                    wet = process("dynamic_tube", audio, rate, mode=mode, bias=.5)
                    spectrum = 20*np.abs(np.fft.rfft(wet[-rate//10:, 0]))/rate
                    self.assertAlmostEqual(spectrum[25], fundamental, delta=.0012)
                    self.assertAlmostEqual(20*np.log10(spectrum[50]/spectrum[25]), second_db, delta=1)

    def test_tone_extremes_under_drive(self):
        for rate in RATES:
            x = .74*np.sin(2*np.pi*250*np.arange(rate//4)/rate)
            for mode, dark, bright in ((0, -11.17, -10.49), (2, -11.48, -10.73)):
                for tone, measured in ((-1, dark), (1, bright)):
                    y = process("dynamic_tube_hq", np.column_stack((x, -x)), rate,
                                mode=mode, tone=tone, bias=.5)
                    self.assertAlmostEqual(20*np.log10(np.std(y[-rate//10:, 0])), measured, delta=.08)

    def test_high_quality_suppresses_folded_harmonics(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                frames = rate//10
                t = np.arange(3*frames) / rate
                tone = .56*np.sin(2*np.pi*7510*t)
                audio = np.column_stack((tone, -tone))
                folded_bin = (rate-4*7510)//10
                for kind, bounds in (("dynamic_tube", (-24, -20)), ("dynamic_tube_hq", (-76, -65))):
                    wet = process(kind, audio, rate, bias=.5)
                    spectrum = np.abs(np.fft.rfft(wet[-frames:, 0]))
                    alias_db = 20*np.log10(spectrum[folded_bin]/spectrum[751])
                    self.assertGreater(alias_db, bounds[0])
                    self.assertLess(alias_db, bounds[1])

    def test_automated_bypass_fades_after_compensation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for rate in RATES:
                with self.subTest(rate=rate):
                    on, off, frames = rate//20, 3*rate//20, rate//5
                    t = np.arange(frames) / rate
                    tone = .43*np.sin(2*np.pi*247*t)
                    dry = np.column_stack((tone, -tone)).astype(np.float32)
                    wet = process("dynamic_tube_hq", np.pad(dry, ((0, 4), (0, 0))), rate, bias=.55)[4:]
                    track = audio_track(folder, "Tube", rate, dry)
                    lane = [[0, 0], [2*on/rate, 1], [2*off/rate, 0]]
                    track["effects"] = [dict(kind="dynamic_tube_hq", controls=dict(active=0, bias=.55),
                                             automation=dict(active=lane))]
                    song = dict(tempo=120, end=0, tracks=[track], returns=[], main=strip("Main"))
                    output = folder / "bypass.wav"
                    render(song, output, rate, frames=frames)
                    actual = sf.read(output)[0]
                    frame = np.arange(frames)
                    progress = np.clip(np.minimum(frame-on, off+rate//1000-frame)/(rate//1000), 0, 1)
                    blend = (.5-.5*np.cos(np.pi*progress))[:, None]
                    np.testing.assert_allclose(actual, (1-blend)*dry + blend*wet, atol=5e-7, rtol=0)

    def test_rectified_envelope_channels_recover_independently(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                t = np.arange(rate) / rate
                carrier = np.exp(2j*np.pi*430*t)
                quiet = .012*carrier.imag
                audio = np.column_stack((quiet+.54*((t>=.20)&(t<.40)),
                                         quiet-.54*((t>=.65)&(t<.83))))
                result = process("dynamic_tube", audio, rate, bias=.43, envelope=2.5,
                                 attack_ms=5, release_ms=150)
                for start, channel in ((.465, 0), (.895, 1)):
                    region = (t>=start)&(t<start+.025)
                    probe = carrier[region]*np.hanning(region.sum())
                    response = np.abs(probe @ result[region])
                    self.assertLess(response[channel], .15*response[1-channel])
                    self.assertGreater(response[1-channel], .2)
