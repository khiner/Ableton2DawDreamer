"""Check Drift's basic envelope and clip controller playback against Live."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert, parse
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
from tests.test_render import render_cli


class DriftMeasurements(unittest.TestCase):
    def test_attack_sweep_retriggers_from_the_releasing_voice(self):
        song = parse(FIXTURES / "devices/Drift.als")
        track = song["tracks"][0]
        track.update(effects=[], sends={}, notes=[(69, 100, .25+i, .49) for i in range(8)])
        song["end"] = 8
        self.assertFalse(track["instrument"]["controls"]["polyPhaseReset"])
        track["instrument"]["automation"] = {"attack": [
            [0, .002], [1, .002], [3, .32], [4.75, .32], [7, .002]]}
        output = Path(self.enterContext(TemporaryDirectory())) / "attack.wav"
        # Live 12.4.17, 20 ms windows on the rising ramp, plateau and falling ramp.
        for rate in (44100, 48000):
            render(song, output, rate, tail=0)
            audio, _ = sf.read(output)
            levels = [10*np.log10(np.mean(audio[round(t*rate):round((t+.02)*rate)]**2))
                      for t in (1.14, 1.18, 1.64, 1.79, 2.68, 2.78)]
            np.testing.assert_allclose(levels, [-31.13, -23.40, -40.54, -26.77, -28.46, -21.98], atol=.15)

    def test_basic_profile_against_live(self):
        source = FIXTURES / "devices/Drift.als"
        song = parse(source)
        with TemporaryDirectory() as folder:
            output = Path(folder) / "drift.wav"
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    render(song, output, rate, tail=0)
                    live, _ = sf.read(FIXTURES / "audio" / str(rate) / "Drift.aif")
                    actual, _ = sf.read(output)
                    actual = actual[rate // 2:rate // 2 + len(live)]
                    for start, end in ((.05, .20), (.28, .40), (.45, .55), (1.05, 1.20)):
                        frames = slice(round(start * rate), round(end * rate))
                        expected = np.linalg.norm(live[frames], axis=0)
                        generated = np.linalg.norm(actual[frames], axis=0)
                        self.assertGreater(min(expected), .01)
                        self.assertLess(max(abs(20 * np.log10(generated / expected))), .5)

    def test_portable_drift_matches_live(self):
        rate = 44100
        name = "Drift Voice Controller Holdout"
        source = FIXTURES / "instrument_probes" / f"{name} GUI Saved.als"
        tracks = parse(source)["tracks"]
        self.assertAlmostEqual(tracks[1]["instrument"]["poly_voice_depth"], .73)
        self.assertEqual(set(tracks[-1]["instrument"]["automation"]),
                         {"driftHostWheel", "driftHostPressure"})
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
                    expected = np.linalg.norm(live[excerpt_start:excerpt_end], axis=0)
                    excerpt_start = excerpt_end
                    generated = np.linalg.norm(actual[frames], axis=0)
                    self.assertGreater(min(expected), .01)
                    self.assertLess(max(abs(20 * np.log10(generated / expected))), .5)
