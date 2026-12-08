"""Check Operator's FM algorithms and maximum feedback against Live."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import parse
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
RATE = 44100


class OperatorFmTests(unittest.TestCase):
    def test_four_oscillator_algorithms_against_live(self):
        self.check_correlation("Operator Algorithms", range(11), .23, .60, .998)

    def test_maximum_feedback_against_live(self):
        self.check_correlation("Operator FM Transfer", (10,), .20, 1.40, .9998)

    def check_correlation(self, name, cases, begin, end, minimum):
        song = parse(FIXTURES / "instrument_probes" / f"{name}.als")
        self.assertEqual(len(song["tracks"]), 11)
        song["tracks"] = [song["tracks"][case] for case in cases]
        live, _ = sf.read(FIXTURES / "audio" / str(RATE) / f"{name} Excerpts.aif")
        with TemporaryDirectory() as directory:
            output = Path(directory) / "fm.wav"
            render(song, output, RATE, tail=0)
            actual, _ = sf.read(output)
        # Live excerpts are packed in case order from the original [2 * case + begin,
        # 2 * case + end) second windows. The render uses those original positions.
        excerpt_start = 0
        for case, track in zip(cases, song["tracks"], strict=True):
            with self.subTest(case=track["name"]):
                frames = slice(round((2 * case + begin) * RATE), round((2 * case + end) * RATE))
                excerpt_end = excerpt_start + frames.stop - frames.start
                x, y = live[excerpt_start:excerpt_end], actual[frames]
                excerpt_start = excerpt_end
                correlation = np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y))
                self.assertGreater(correlation, minimum)
