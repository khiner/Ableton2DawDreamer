"""Check Simpler read speed under pitch bend and Re-Pitch."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert, parse
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
from tests.test_render import render_cli


class SimplerPlaybackTests(unittest.TestCase):
    def test_bend_keeps_fractional_speed_late_in_a_sample(self):
        song = parse(FIXTURES / "devices/Simpler.als")
        track, = song["tracks"]
        track.update(notes=[(60, 100, 0, 4)], midi_controllers={"pitch_bend": [[0, 0], [2, 1], [4, 1]]})
        with TemporaryDirectory() as folder:
            source, output = Path(folder)/"tone.wav", Path(folder)/"render.wav"
            sf.write(source, .3*np.sin(2*np.pi*330*np.arange(4*48000)/48000), 48000)
            track["instrument"].update(sample=str(source), end=4*48000)
            for rate in (44100, 48000):
                render(song, output, rate, tail=0)
                audio = sf.read(output)[0][rate*3//2:rate*2, 0]
                peak = np.argmax(abs(np.fft.rfft(audio*np.hanning(len(audio)), 4*rate))) / 4
                self.assertAlmostEqual(peak, 440.5, delta=.25)

    def test_native_reverse_trigger_against_live(self):
        name = "Simpler Native Reverse Trigger"
        source = FIXTURES / "instrument_probes" / f"{name}.als"
        track, = parse(source)["tracks"]
        instrument = track["instrument"]
        self.assertFalse(instrument.get("reverse"))
        self.assertIn("warp_map", instrument)
        self.assertTrue(instrument["sample"].endswith(" R.wav"))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            project = root / "simpler"
            convert(source, project)
            output = root / "reverse.wav"
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    render_cli(project, output, rate, "--tail", "0", cwd=root)
                    live, _ = sf.read(FIXTURES / "audio" / str(rate) / f"{name}.aif")
                    actual, _ = sf.read(output)
                    self.assertEqual(actual.shape, live.shape)
                    for start in (0, .7, 1.4):
                        frames = slice(round(start * rate), round((start + .2) * rate))
                        expected, generated = live[frames], actual[frames]
                        relative_error = np.linalg.norm(generated - expected) / np.linalg.norm(expected)
                        self.assertLess(20 * np.log10(relative_error), -25)
