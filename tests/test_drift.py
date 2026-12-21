"""Check Drift's basic envelope and clip controller playback against Live."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert, parse
from ableton2dawdreamer.runtime.voice_schedule import allocate, control_buffer
from tests import FIXTURES
from tests.test_render import render_audio, render_cli


class DriftMeasurements(unittest.TestCase):
    def setUp(self):
        self.song = parse(FIXTURES / "devices/Drift.als")
        self.track = self.song["tracks"][0]

    def check_level(self, actual, live):
        expected = np.linalg.norm(live, axis=0)
        self.assertGreater(min(expected), .01)
        self.assertLess(max(abs(20 * np.log10(np.linalg.norm(actual, axis=0) / expected))), .5)

    def test_free_running_voice_banks(self):
        keys = [48, 53, 60, 63, 50, 55, 52, 62]
        notes = [(k, 80 + 12*(i % 4), .25 + i*.71, .25) for i, k in enumerate(keys)]
        self.track.update(effects=[], sends={}, notes=notes)
        for rate in (44100, 48000):
            x = render_audio(self.song, rate, frames=3*rate)[:, 0]
            # Fundamental phase at each attack, measured in Live 12.4.17.
            for (key, _, beat, _), phase in zip(notes, [-84, -14, 58, 129, -85, -16, 58, 128]):
                hz = 440*2**((key-69)/12)
                i = round((beat/2+.031)*rate) + np.arange(int(.093*rate))
                carrier = np.exp(-2j*np.pi*hz*(i/rate-beat/2))
                self.assertAlmostEqual(np.angle(x[i] @ (np.hanning(len(i))*carrier), deg=True), phase, delta=6)

    def test_render_ends_during_voice_steal(self):
        patch = dict(self.track["instrument"], voices=1)
        notes = [(60+i, 100, i/4, 1) for i in range(3)]
        for rate in (44100, 48000):
            slot, = allocate(patch, notes, 120, rate, .1)
            stop = slot[1].start + 12
            full = control_buffer(slot, rate, .1, drift=True)
            short = control_buffer(slot, rate, .1, stop, drift=True)
            np.testing.assert_array_equal(short, full[:, :stop])

    def test_recycled_bank_phase(self):
        # Live's first four oscillators wake up again after 32 attacks.
        notes = [(45 + 7*i % 19, 92, .25 + .362*i, .192) for i in range(36)]
        self.track.update(effects=[], sends={}, notes=notes)
        self.track["instrument"]["controls"]["release"] = .62
        for rate in (44100, 48000):
            audio = render_audio(self.song, rate, frames=7*rate)[:, 0]
            for (key, _, beat, _), expected in zip(notes[32:], [19, -138, 5, -122]):
                i = round((beat/2+.025)*rate) + np.arange(round(.07*rate))
                hz = 440*2**((key-69)/12)
                carrier = np.exp(-2j*np.pi*hz*(i/rate-beat/2))
                phase = np.angle(audio[i] @ (np.hanning(len(i))*carrier), deg=True)
                self.assertAlmostEqual(phase, expected, delta=6)

    def test_attack_sweep_retriggers_from_the_releasing_voice(self):
        self.track.update(effects=[], sends={}, notes=[(69, 100, .25+i, .49) for i in range(8)])
        self.song["end"] = 8
        self.assertFalse(self.track["instrument"]["controls"]["polyPhaseReset"])
        self.track["instrument"]["automation"] = {"attack": [
            [0, .002], [1, .002], [3, .32], [4.75, .32], [7, .002]]}
        # Live 12.4.17, 20 ms windows on the rising ramp, plateau and falling ramp.
        for rate in (44100, 48000):
            audio = render_audio(self.song, rate, tail=0)
            levels = [10*np.log10(np.mean(audio[round(t*rate):round((t+.02)*rate)]**2))
                      for t in (1.14, 1.18, 1.64, 1.79, 2.68, 2.78)]
            np.testing.assert_allclose(levels, [-31.13, -23.40, -40.54, -26.77, -28.46, -21.98], atol=.15)

    def test_basic_profile_against_live(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                live = sf.read(FIXTURES / "audio" / str(rate) / "Drift.aif")[0]
                actual = render_audio(self.song, rate, tail=0)[rate // 2:rate // 2 + len(live)]
                for start, end in ((.05, .20), (.28, .40), (.45, .55), (1.05, 1.20)):
                    frames = slice(round(start * rate), round(end * rate))
                    self.check_level(actual[frames], live[frames])

    def test_portable_drift_matches_live(self):
        rate = 44100
        name = "Drift Voice Controller Holdout"
        source = FIXTURES / "instrument_probes" / f"{name} GUI Saved.als"
        tracks = parse(source)["tracks"]
        self.assertAlmostEqual(tracks[1]["instrument"]["poly_voice_depth"], .73)
        self.assertEqual(set(tracks[-1]["midi_controllers"]),
                         {"cc1", "channel_pressure"})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            project = root / "drift"
            convert(source, project)
            output = root / "drift.wav"
            render_cli(project, output, rate, cwd=root)
            live, _ = sf.read(FIXTURES / "audio" / str(rate) / f"{name} Excerpts.aif")
            actual, _ = sf.read(output)
            # Live packs the wheel, pressure, and dual-lane windows in slot order.
            # Each window starts .72 seconds and ends .85 seconds into its original three-second slot.
            excerpt_start = 0
            for slot in (2, 3, 4):
                with self.subTest(slot=slot):
                    frames = slice(round((3 * slot + .72) * rate), round((3 * slot + .85) * rate))
                    excerpt_end = excerpt_start + frames.stop - frames.start
                    self.check_level(actual[frames], live[excerpt_start:excerpt_end])
                    excerpt_start = excerpt_end
