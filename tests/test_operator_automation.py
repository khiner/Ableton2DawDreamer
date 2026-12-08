"""Check Operator's clip controller lanes on a sounding voice."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert
from tests import FIXTURES
from tests.test_render import render_cli


class OperatorAutomationTests(unittest.TestCase):
    def test_operator_midi_envelope_routes_against_live(self):
        name = "Operator MIDI Envelopes"
        path = FIXTURES / "instrument_probes" / f"{name}.als"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            project = root / "controller"
            convert(path, project)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    output = root / "controller.wav"
                    render_cli(project, output, rate)
                    live = sf.read(FIXTURES / "audio" / str(rate) / f"{name}.aif")[0]
                    actual = sf.read(output)[0]
                    for start in (.3, .53, 1.53, 2.53, 3.03):
                        section = slice(round(start*rate), round((start+.06)*rate))
                        np.testing.assert_allclose(
                            np.sqrt(np.mean(actual[section]**2, axis=0)),
                            np.sqrt(np.mean(live[section]**2, axis=0)),
                            atol=.0003,
                        )
                    segment = actual[round(.53*rate):round(.61*rate), 0]
                    bins = np.fft.rfftfreq(16*rate, 1/rate)
                    spectrum = np.fft.rfft(segment*np.hanning(len(segment)), 16*rate)
                    self.assertAlmostEqual(bins[np.argmax(np.abs(spectrum))], 636.13, delta=.3)
