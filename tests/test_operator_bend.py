"""Control-clock and accumulated phase regressions for the saved Operator bend."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import parse
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES


class OperatorBendTests(unittest.TestCase):
    def test_pitch_bend_matches_live(self):
        song = parse(FIXTURES / "instrument_probes/Operator Pitch Bend.als")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bend.wav"
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    render(song, path, rate, tail=0)
                    audio = sf.read(path)[0]
                    reference = sf.read(FIXTURES / "audio" / str(rate) / "Operator Pitch Bend.aif")[0]
                    ratio = np.linalg.norm(audio - reference) / np.linalg.norm(reference)
                    self.assertLess(20 * np.log10(ratio), -55)

    def test_antialias_uses_project_rate_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bend.wav"
            for rate in (44100, 48000):
                song = parse(FIXTURES / "instrument_probes/Operator Pitch Bend.als")
                song["tracks"][0]["instrument"]["controls"]["opAntiAlias"] = 1
                render(song, path, rate, tail=0)
                audio = sf.read(path)[0]
                reference = sf.read(FIXTURES / "audio" / str(rate) / "Operator Pitch Bend.aif")[0]
                n = round(.05 * rate)
                carrier = np.hanning(n) * np.exp(-2j*np.pi*440*np.arange(n)/rate)
                phase = []
                for t in (.2, 1.78):
                    start = round(t*rate)
                    section = slice(start, start+n)
                    phase.append(np.angle((carrier @ audio[section,0]) /
                                          (carrier @ reference[section,0]), deg=True))
                # Both windows have the same carrier and decimator delay.
                self.assertLess(abs(phase[1]-phase[0]), .5)
