import unittest

from tests import FIXTURES
from tests.measure_midi import predicted, recorded_events, tracks

MIDI_FIXTURES = FIXTURES / "midi"


class SimultaneousNoteTests(unittest.TestCase):
    def test_ordered_post_fx_recordings(self):
        for name in ("Simultaneous Bypass Recorded", "Simultaneous Recorded"):
            with self.subTest(fixture=name):
                tempo, (source, recorder) = tracks(MIDI_FIXTURES / f"{name}.als")
                generated = predicted(source, tempo)
                recorded = recorded_events(recorder, order_by_id=True)
                self.assertEqual(len(recorded), 96)
                self.assertEqual(generated, recorded)


if __name__ == "__main__":
    unittest.main()
