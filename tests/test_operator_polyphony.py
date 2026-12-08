"""Check same-key voice reuse while an earlier note is still occupied."""

import unittest

from ableton2dawdreamer.runtime.operator_voices import allocate


class OperatorPolyphonyTests(unittest.TestCase):
    def test_same_key_retrigger_reuses_the_sounding_slot(self):
        notes = [(69, 100, 0, .4), (69, 100, .2, .4)]
        device = {"kind": "operator", "voices": 2, "controls": {"release": .1}}
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                slot, = allocate(dict(device, retrigger=True), notes, 120, rate, .1)
                first, second = slot
                self.assertTrue(second.stolen)
                self.assertEqual(second.start, round(.1 * rate))
                self.assertEqual(first.free, first.end + round(.1 * rate))

                slots = allocate(dict(device, retrigger=False), notes, 120, rate, .1)
                self.assertEqual([len(slot) for slot in slots], [1, 1])
                self.assertFalse(slots[1][0].stolen)
