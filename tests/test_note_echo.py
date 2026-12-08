"""Compare stock Note Echo's offline scheduler against Live 12 Post FX captures."""
from copy import deepcopy
import unittest

from ableton2dawdreamer.convert import ConversionError, parse
from ableton2dawdreamer.midi_devices import parse_midi
from ableton2dawdreamer.runtime.midi import UnboundedNoteEcho, apply_midi
from tests import FIXTURES
from tests.live_set_xml import read, set_value
from tests.measure_midi import events, midi, recorded_events, recording_pairs, tracks

MIDI_FIXTURES = FIXTURES / "midi"
RENDER_SET = MIDI_FIXTURES / "Note Echo Render.als"


class NoteEchoTests(unittest.TestCase):
    def test_post_effect_recordings(self):
        for name, skipped, count in (
            ("Note Echo Detail Recorded", {"MPE active"}, 18),
            ("Note Echo Collisions Recorded", set(), 24),
        ):
            path = MIDI_FIXTURES / f"{name}.als"
            _, channels = tracks(path)
            cases = {label for label, _, _ in recording_pairs(channels)} - skipped
            with self.subTest(recording=name):
                report = midi(path, release=True, cases=cases, velocity_tolerance=0)
                self.assertEqual(len(report), count)
                for case, result in report.items():
                    with self.subTest(case=case):
                        self.assertGreater(result["recorded"], 0)
                        self.assertTrue(result["passed"], result["differences"][:3])

    def test_sample_coincident_priority_varies_between_live_captures(self):
        takes = []
        for name, first, second in (
            ("Note Echo Collisions 44100 512 Recorded", (71, .375), (50, .375)),
            ("Note Echo Collisions Recorded", (72, .25), (48, .5)),
        ):
            with self.subTest(recording=name):
                tempo, channels = tracks(MIDI_FIXTURES / f"{name}.als")
                source, recorder = next((s, r) for label, s, r in recording_pairs(channels)
                                        if label == "Collision lengths 11")
                device = source.find(".//MxDeviceMidiEffect")
                takes.append((tempo, events(source), parse_midi(device, tempo)))
                attacks = recorded_events(recorder)
                self.assertEqual(len(attacks), 12)
                for note, beat, expected in zip(attacks[2:4], (2.125, 2.625), (first, second)):
                    self.assertEqual(note[:2], (60, expected[0]))
                    self.assertAlmostEqual(note[2], beat, delta=.00006)
                    self.assertAlmostEqual(note[3], expected[1], delta=.00006)
        self.assertEqual(takes[0], takes[1])

    def test_converter_only_accepts_verified_patch_and_current_controls(self):
        source = read(RENDER_SET)
        device = source.find(".//MxDeviceMidiEffect")
        parsed = parse_midi(device, 120)
        self.assertEqual(parsed, {"type": "note_echo", "enabled": True, "mute": True, "pitch": 4,
                                  "feedback": .45, "delay_gain": 1, "milliseconds": 250})
        self.assertEqual(parse(RENDER_SET)["tracks"][0]["midi"][-1]["name"], "Note Echo")
        spoof = deepcopy(device)
        set_value(spoof, "UserName", "Note Echo")
        set_value(spoof, "PatchSlot/Value/MxPatchRef/FileRef/OriginalCrc", 0)
        self.assertIsNone(parse_midi(spoof, 120))
        other_max = FIXTURES / "negative" / "Note Echo - Other Max Device.als"
        with self.assertRaisesRegex(ConversionError, r"MxDeviceMidiEffect \[3\] \(Note Echo\): unsupported"):
            parse(other_max)
        set_value(device, "UserName", "A renamed device")
        self.assertEqual(parse_midi(device, 120), parsed)
        _, channels = tracks(MIDI_FIXTURES / "Note Echo Detail Recorded.als")
        mpe_source = next(s for name, s, _ in recording_pairs(channels) if name == "MPE active")
        mpe = mpe_source.find(".//MxDeviceMidiEffect")
        with self.assertRaisesRegex(ValueError, "Note Echo MPE"):
            parse_midi(mpe, 120)
        set_value(mpe, "On", False)
        self.assertEqual(parse_midi(mpe, 120), {"type": "note_echo", "enabled": False})

    def test_unity_feedback_requires_stop_and_releases_at_the_boundary(self):
        device = dict(type="note_echo", mute=True, pitch=0, delay_gain=1, feedback=1, milliseconds=200)
        notes = [(60, 101, 1.125, .125)]
        with self.assertRaisesRegex(UnboundedNoteEcho, "requires --tail"):
            apply_midi(notes, [device], 120, end_beat=2)
        bounded = apply_midi(notes, [device], 120, end_beat=2, echo_end_beat=2)
        self.assertEqual(len(bounded), 2)
        self.assertEqual(bounded[0], (60, 101, 1.525, .125))
        self.assertAlmostEqual(bounded[-1][2] + bounded[-1][3], 2)
        self.assertEqual(apply_midi(notes, [dict(device, delay_gain=0)], 120), [])


if __name__ == "__main__":
    unittest.main()
