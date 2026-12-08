import unittest

from ableton2dawdreamer.convert import ConversionError, parse
from tests import FIXTURES


class ReferenceSets(unittest.TestCase):
    def test_device_pairs(self):
        folder = FIXTURES
        for name, control in (("Utility", "LegacyMode"), ("Operator", "Globals/NumVoices"),
                              ("Pitch", "RangeMode")):
            with self.subTest(device=name):
                song = parse(folder / "devices" / (name + ".als"))
                self.assertEqual(len(song["tracks"]), 1)
                with self.assertRaises(ConversionError) as error:
                    parse(folder / "negative" / (name + ".als"))
                self.assertIn(control, str(error.exception))
                self.assertIn("Sine A", str(error.exception))


if __name__ == "__main__":
    unittest.main()
