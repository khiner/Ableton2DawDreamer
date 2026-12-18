"""Check that automatic render length includes an Operator FM release."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import parse
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES


class GlobalEnvelopeTests(unittest.TestCase):
    def test_fm_release_extends_beyond_the_arrangement(self):
        song = parse(FIXTURES / "instrument_probes/Operator MIDI Envelopes.als")
        song["end"] = 1
        track, = song["tracks"]
        track["notes"] = [(69, 100, 0, 1)]
        instrument = track["instrument"]
        track.pop("midi_controllers")
        instrument["controls"]["opRelease0"] = .2
        instrument["release_seconds"] = .2
        with TemporaryDirectory() as folder:
            output = Path(folder) / "release.wav"
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    render(song, output, rate)
                    audio, _ = sf.read(output)
                    note_off = rate // 2
                    self.assertGreater(len(audio), note_off + rate // 10)
                    early_release = audio[note_off:note_off + rate // 50]
                    late_release = audio[note_off + rate // 10:]
                    self.assertGreater(np.max(np.abs(early_release)), .01)
                    self.assertLess(np.max(np.abs(late_release)), .01)
