"""Check current Erosion's saved controls, delay modulation, and portable replay."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.audio_effects import parse_effect
from ableton2dawdreamer.runtime.render import render
from tests.live_set_xml import envelope, insert, read, saved_device, set_value
from tests.test_device_routing import audio_track, moved_project
from tests.test_effects import RATES, process
from tests.test_mix_stems import strip
from tests.test_render import ROOT, render_cli


SAVED = dict(On=True, Amount=.2, Frequency=500, FilterWidth=1, NoiseBlend=.5, StereoWidth=.25)


class ErosionTests(unittest.TestCase):
    def test_current_schema_keeps_all_five_controls(self):
        device = saved_device("Erosion2", SAVED | dict(Frequency=18000.0059, FilterWidth=.1))
        self.assertEqual(parse_effect(device, 120), dict(kind="erosion", controls=dict(
            active=1, amount=.2, frequency_hz=18000.0059, filter_width=.1, noise_blend=.5, stereo_width=.25,
        )))
        set_value(device, "Amount", "nan")
        with self.assertRaisesRegex(ValueError, "Erosion2/Amount"):
            parse_effect(device, 120)
        device.tag = "Erosion"
        self.assertIsNone(parse_effect(device, 120))

    def test_sine_depth_stereo_and_amount_zero(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                frame = np.arange(rate)
                ramp = np.repeat((.36*frame/rate)[:, None], 2, axis=1).astype("float32")
                parameters = dict(amount=.75, frequency_hz=733, noise_blend=0, stereo_width=1)
                output = process("erosion", ramp, rate, **parameters)
                dry = process("erosion", ramp, rate, amount=0)
                latency = int(.002 * rate)
                np.testing.assert_array_equal(process("erosion", ramp, rate, active=0)[latency:], ramp[:-latency])
                window = slice(rate // 5, rate * 4 // 5)
                delay = (dry - output)[window] * rate / .36
                np.testing.assert_allclose(delay[:, 0], -delay[:, 1], atol=.02)
                self.assertAlmostEqual(np.max(abs(delay[:, 0])), .00016*rate*.75, delta=.025)
                cycle = np.fft.rfftfreq(len(delay), 1/rate)[np.argmax(abs(np.fft.rfft(delay[:, 0])))]
                self.assertAlmostEqual(cycle, 733, delta=1)

    def test_portable_automation_and_noise_stem_replay(self):
        tree = read(ROOT / "examples/Sine Send.als")
        main = tree.find("LiveSet/MainTrack")
        device = insert(main, "Erosion2", SAVED | dict(On=False))
        envelope(main, device, "On", 30200, "BoolEvent", [(-1, False), (2.1, True)])
        lanes = dict(Amount=(.125, 1), Frequency=(19.9999981, 18000.0059), FilterWidth=(.1, 2.5),
                     NoiseBlend=(1, .82), StereoWidth=(.25, 1))
        for target, (field, (start, finish)) in enumerate(lanes.items(), 30201):
            envelope(main, device, field, target, "FloatEvent", [(-1, start), (2, start), (3.4, finish)])
        with TemporaryDirectory() as temp:
            work = Path(temp)
            project, arrangement = moved_project(work, tree)
            effect = arrangement["main"]["effects"][-1]
            self.assertEqual(effect["kind"], "erosion")
            self.assertEqual(set(effect["automation"]), {
                "active", "amount", "frequency_hz", "filter_width", "noise_blend", "stereo_width",
            })
            for rate in RATES:
                with self.subTest(rate=rate):
                    destination, stems = work / "mix.wav", work / f"stems-{rate}"
                    render_cli(project, destination, rate, "--mix-stems", stems, cwd=work)
                    mix, actual_rate = sf.read(destination, dtype="float32")
                    self.assertEqual(actual_rate, rate)
                    self.assertTrue(np.isfinite(mix).all())
                    contributions = [sf.read(p, dtype="float32")[0] for p in stems.glob("*.wav")]
                    self.assertGreaterEqual(len(contributions), 2)
                    np.testing.assert_allclose(sum(contributions), mix, atol=6e-7)
                    render_cli(project, destination, rate, cwd=work)
                    np.testing.assert_array_equal(sf.read(destination, dtype="float32")[0], mix)

    def test_noise_channel_relationships_and_automatic_tail(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            for rate in RATES:
                with self.subTest(rate=rate):
                    frame = np.arange(rate)
                    ramp = np.repeat((.4*frame/rate)[:, None], 2, axis=1).astype("float32")
                    dry = process("erosion", ramp, rate, amount=0)
                    for width, correlation in ((0, 1), (.5, 2**-.5), (1, 0)):
                        noise = process("erosion", ramp, rate, amount=1, frequency_hz=800,
                                        noise_blend=1, stereo_width=width)
                        displacement = ((dry - noise) * rate / .4)[rate // 10:]
                        self.assertAlmostEqual(np.corrcoef(displacement.T)[0, 1], correlation, delta=.04)
                        self.assertAlmostEqual(np.std(displacement[:, 0]), .00016*rate*.77, delta=.28)

                    pulse = np.zeros((round(.06*rate), 2), dtype="float32")
                    pulse[-1, 0] = .7
                    track = audio_track(work, "pulse", rate, pulse)
                    effect = dict(kind="erosion", controls=dict(amount=1, frequency_hz=20, noise_blend=0))
                    song = dict(tempo=120, end=0, tracks=[track], returns=[], main=strip("Main", effects=[effect]))
                    automatic, extended = work / "auto.wav", work / "extended.wav"
                    render(song, automatic, rate)
                    samples, _ = sf.read(automatic, dtype="float32")
                    self.assertGreater(np.max(abs(samples[len(pulse):, 0])), .1)
                    render(song, extended, rate, frames=len(samples) + 256)
                    more, _ = sf.read(extended, dtype="float32")
                    np.testing.assert_array_equal(samples, more[:len(samples)])
                    np.testing.assert_array_equal(more[len(samples):], 0)

    def test_independent_noise_inserts(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            rate = 48000
            ramp = np.repeat((.4*np.arange(rate)/rate)[:, None], 2, axis=1)
            tracks = [audio_track(work, name, rate, ramp) for name in ("first", "second")]
            for track in tracks:
                track["effects"] = [dict(kind="erosion", controls=dict(amount=1, noise_blend=1))]
            render(dict(tempo=120, end=2, tracks=tracks, returns=[], main=strip("Main")),
                   work / "mix.wav", rate, mix_stems=work / "stems")
            motion = [(sf.read(path)[0][:rate] - ramp)[500:-500, 0]
                      for path in (work / "stems").glob("*.wav")]
            self.assertEqual(len(motion), 2)
            self.assertLess(abs(np.corrcoef(motion)[0, 1]), .15)

    def test_held_sine_phase(self):
        for rate, measured in ((44100, [.955, -.229, -.574, -.622, .954]),
                               (48000, [.999, -.423, -.129, -.387, .930])):
            ramp = .36*(np.arange(rate*1.3)/rate - 1)
            y = process("erosion", np.column_stack((ramp, ramp)), rate,
                        frequency_hz=4850, amount=1, noise_blend=0)
            frames = np.rint(rate*np.array([.203, .601, .905, 1.132, 1.237])).astype(int)
            delay = (ramp[frames] - y[frames + int(.002*rate), 0])*rate/.36
            np.testing.assert_allclose((delay - (.002*rate % 1))/(.00016*rate), measured, atol=.012)

    def test_frequency_sweep_read_head(self):
        # Invert a linear ramp to recover the signed modulation at six
        # instants from Live's 49 Hz to 12.931 kHz sweep.
        with TemporaryDirectory() as directory:
            for rate, measured in ((44100, [.113, -.990, .198, -.992, -.338, -.608]),
                                   (48000, [.068, -.893, .895, .430, .342, -.368])):
                ramp = .36*(np.arange(3*rate)/rate - 1)
                track = audio_track(Path(directory), "ramp", rate, np.column_stack((ramp, ramp)))
                track["effects"] = [dict(kind="erosion", controls=dict(amount=.86, noise_blend=0),
                                         automation=dict(frequency_hz=[[0, 49], [1.2, 49], [4.02, 12931]]))]
                path = Path(directory) / "sweep.wav"
                render(dict(tempo=120, end=6, tracks=[track], returns=[], main=strip("Main")), path, rate)
                frames = np.rint(rate*np.array([.738, 1.095, 1.311, 1.693, 1.89, 1.97])).astype(int)
                delay = (ramp[frames] - sf.read(path)[0][frames, 0])*rate/.36
                np.testing.assert_allclose((delay - (.002*rate % 1))/(.00016*rate*.86), measured, atol=.012)

    def test_separated_clips_restart_the_sine_clock(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            for rate in RATES:
                with self.subTest(rate=rate):
                    n = rate // 8
                    original = np.column_stack((np.linspace(-.2, .3, n), np.linspace(.3, -.2, n)))
                    track = audio_track(work, "source", rate, original)
                    clips = track["audio_clips"]
                    starts = (101, 2 * n + 359)
                    settings = clips[0]
                    clips[:] = [settings | dict(start=2*s/rate, end=2*(s+n)/rate) for s in starts]
                    effect = dict(kind="erosion", controls=dict(
                        amount=1, frequency_hz=413.87, noise_blend=0, stereo_width=.82,
                    ))
                    song = dict(tempo=120, end=0, tracks=[track], returns=[], main=strip("Main", effects=[effect]))
                    output = work / "clock.wav"
                    render(song, output, rate)
                    samples, _ = sf.read(output, dtype="float32")
                    early, late = (samples[s+512:s+n-512] for s in starts)
                    np.testing.assert_array_equal(early, late)
