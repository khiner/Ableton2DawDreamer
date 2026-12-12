"""Pedal controls and portable Arrangement automation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.pedal import AUTOMATION, parse_effect
from tests.live_set_xml import envelope, saved_device, signal_set
from tests.test_device_routing import moved_project
from tests.test_effects import process
from tests.test_render import render_cli


def saved_pedal(*, hq=True, **settings):
    fields = dict(On=True, Type=0, Gain=0, Output=0, Bass=0, Mid=0, Treble=0,
                  MidFreq=1, Sub=False, DryWet=1)
    return saved_device("Pedal", fields | settings, manual=True, Oversampling=hq)


class PedalTests(unittest.TestCase):
    def test_saved_controls_and_diagnostics(self):
        device = saved_pedal(Type=2, Gain=.63, Output=-4.3, Bass=-.47, Mid=.19,
                             Treble=.29, MidFreq=0, Sub=True, DryWet=.87)
        self.assertEqual(parse_effect(device, 120), {
            "kind": "pedal_hq", "controls": dict(active=1, mode=2, gain=.63, output_db=-4.3,
                                             bass=-.47, mid=.19, treble=.29, mid_shift=0,
                                             sub=1, wet=.87),
        })
        self.assertEqual(parse_effect(saved_pedal(hq=False), 120)["kind"], "pedal")
        for field, setting in (("Type", 3), ("MidFreq", 1.5), ("Gain", "NaN"), ("Sub", 1)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"Pedal/{field}"):
                parse_effect(saved_pedal(**{field: setting}), 120)

    def test_adaptive_tone_and_parallel_mix(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                signal = np.zeros((rate // 8, 2), dtype=np.float32)
                signal[0] = [.001, -.002]
                dry = process("pedal", signal, rate, wet=0, output_db=6)
                np.testing.assert_array_equal(dry, signal)
                wet = process("pedal", signal, rate)
                mixed = process("pedal", signal, rate, wet=.5, output_db=6)
                np.testing.assert_allclose(mixed, .5*signal + .5*10**.3*wet, atol=1e-9)
                frequencies = np.array([94, 520, 1045, 1840, 8000])
                basis = np.exp(-2j*np.pi*frequencies[:, None]*np.arange(len(signal)) / rate)
                ref = basis @ wet[:, 0]
                for column, controls, expected in (
                    (0, dict(bass=1), 13.47),
                    (1, dict(mid=1, mid_shift=0), 7.98),
                    (2, dict(mid=1, mid_shift=1), 7.21),
                    (3, dict(mid=1, mid_shift=2), 6.80),
                    (4, dict(treble=1), 14.1),
                    (0, dict(sub=1), 7.35),
                ):
                    response = basis @ process("pedal", signal, rate, **controls)[:, 0]
                    self.assertAlmostEqual(20*np.log10(abs(response[column]/ref[column])),
                                           expected, delta=.55)

    def test_distort_hq_suppresses_early_folded_harmonics(self):
        frequency = 7510
        for rate, alias in ((44100, 5590), (48000, 1630)):
            with self.subTest(rate=rate):
                samples = np.arange(rate // 4)
                tone = .43*np.sin(2*np.pi*frequency*samples/rate)
                audio = np.column_stack((tone, tone))
                for_quality = []
                for kind in ("pedal", "pedal_hq"):
                    wet = process(kind, audio, rate, mode=1, gain=1)
                    spectrum = abs(np.fft.rfft(wet[rate//10:rate//5, 0]))
                    for_quality.append(spectrum[alias//10] / spectrum[frequency//10])
                self.assertGreater(for_quality[0], .02)
                self.assertLess(for_quality[1], .12*for_quality[0])

    def test_automated_hq_pedal_in_portable_mix_and_stem(self):
        tree = signal_set(4, **{"Loop/LoopEnd": 2.5})
        track = tree.find("LiveSet/Tracks/AudioTrack")
        device = saved_pedal(On=False)
        track.find("DeviceChain/DeviceChain/Devices").append(device)
        targets = dict(On=True, Type=2, Gain=.53, Output=-2.7, Bass=.21, Mid=-.27,
                       Treble=.64, MidFreq=2, Sub=True, DryWet=.78)
        for i, (field, value) in enumerate(targets.items()):
            binding = AUTOMATION[field]
            event = binding[1] if isinstance(binding, tuple) else "FloatEvent"
            initial = device.find(field + "/Manual").get("Value")
            envelope(track, device, field, 3000000+i, event, [(-63072000, initial), (0, initial), (1, value)])

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()

            def program(t):
                return .21 * np.column_stack((np.sin(2*np.pi*261*t), np.cos(2*np.pi*349*t)))

            sf.write(source / "Signal.wav", program(np.arange(120000) / 48000), 48000, subtype="FLOAT")
            project, song = moved_project(root, tree)
            effect = song["tracks"][0]["effects"][0]
            self.assertTrue(effect["enabled"])
            expected = {label if isinstance(label, str) else label[0]
                        for label in AUTOMATION.values()}
            self.assertEqual(set(effect["automation"]), expected)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    output = root / f"{rate}.wav"
                    stems = root / f"stems {rate}"
                    render_cli(project, output, rate, "--mix-stems", stems, cwd=root)
                    audio, actual_rate = sf.read(output, always_2d=True)
                    self.assertEqual(actual_rate, rate)
                    self.assertGreater(len(audio), int(2.5 * rate))
                    self.assertTrue(np.isfinite(audio).all())
                    dry = slice(rate//8, rate//4)
                    reference = program(np.arange(2*rate) / rate)
                    np.testing.assert_allclose(audio[dry], reference[dry], atol=5e-5)
                    wet = slice(rate, 2 * rate)
                    dry_at_wet = reference[wet]
                    self.assertGreater(np.sqrt(np.mean((audio[wet] - dry_at_wet)**2)), .035)
                    np.testing.assert_allclose(audio, sum(sf.read(p)[0] for p in stems.glob("*.wav")),
                                               atol=1e-6)
                    self.assertLess(np.max(np.abs(audio[-16:])), 1e-6)
