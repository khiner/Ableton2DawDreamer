"""Check Drift's basic envelope and clip controller playback against Live."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert, parse
from ableton2dawdreamer.instruments import drift
from ableton2dawdreamer.runtime.voice_schedule import allocate, control_buffer
from tests import FIXTURES
from tests.live_set_xml import read, set_value
from tests.test_render import note_phases, render_audio, render_cli


class DriftMeasurements(unittest.TestCase):
    def setUp(self):
        self.song = parse(FIXTURES / "devices/Drift.als")
        self.track = self.song["tracks"][0]

    def check_level(self, actual, live):
        expected = np.linalg.norm(live, axis=0)
        self.assertGreater(min(expected), .01)
        self.assertLess(max(abs(20 * np.log10(np.linalg.norm(actual, axis=0) / expected))), .5)

    def dry_voice(self, notes, seconds, **controls):
        self.track.update(effects=[], sends={}, notes=notes)
        self.track["instrument"]["controls"].update(controls)
        for rate in (44100, 48000):
            yield rate, render_audio(self.song, rate, frames=seconds*rate)[:, 0]

    def test_free_running_voice_banks(self):
        keys = [48, 53, 60, 63, 50, 55, 52, 62]
        notes = [(k, 80 + 12*(i % 4), .25 + i*.71, .25) for i, k in enumerate(keys)]
        for rate, x in self.dry_voice(notes, 3):
            phases = note_phases(x, rate, notes, .031, .093)
            np.testing.assert_allclose(phases, [-84, -14, 58, 129, -85, -16, 58, 128], atol=6, rtol=0)

    def test_phase_after_silent_releases(self):
        notes = [(key, 104, .4 + 1.9*i, .34) for i, key in enumerate([48, 53, 58, 63]*2)]
        for rate, x in self.dry_voice(notes, 8):
            phases = note_phases(x, rate, notes, .012, .09)
            np.testing.assert_allclose(phases, [-84, 43, 25, -168, 33, 159, 141, -52], atol=1.5, rtol=0)
            # A stopped saw left on the filter input biases the next attack.
            offsets = [x[round(s*rate/2):round((s/2+.02)*rate)].mean() for _, _, s, _ in notes]
            np.testing.assert_allclose(offsets, [.001, -.008, -.006, 0, -.007, -.001, 0, .001], atol=.005)

    def test_minimum_amp_release(self):
        device = read(FIXTURES / "devices/Drift.als").find(".//Drift")
        for saved, actual in [(0, .01), (.009, .01), (.011, .011)]:
            set_value(device, "Envelope1_Release", saved)
            self.assertEqual(drift(device)["controls"]["release"], actual)

    def test_note_off_during_attack(self):
        notes = [(55, 100, .4 + 2*i, .018) for i in range(8)]
        expected = {44100: [-86, -48, 71, -170, -51, 68, -173, -54],
                    48000: [-86, -50, 68, -174, -57, 61, 179, -63]}
        for rate, x in self.dry_voice(notes, 8, attack=.23, release=.33):
            np.testing.assert_allclose(note_phases(x, rate, notes, .012, .09), expected[rate], atol=1.5, rtol=0)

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
        for rate, x in self.dry_voice(notes, 7, release=.62):
            np.testing.assert_allclose(note_phases(x, rate, notes[32:], .025, .07), [19, -138, 5, -122], atol=6, rtol=0)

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
