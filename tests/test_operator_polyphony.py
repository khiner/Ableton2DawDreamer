"""Check same-key voice reuse while an earlier note is still occupied."""

import unittest

from ableton2dawdreamer.runtime.voice_schedule import allocate, control_buffer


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

    def test_release_cutoff_limits_the_steal_fade(self):
        controls = dict(attack=.01, sustain=1, release=.05, sensitivity=.5)
        device = dict(kind="operator", voices=2, controls=controls)
        # At a 36 ms gap the louder strike has already fallen silent.
        for rate in (44100, 48000):
            for velocity, delay_ms in ((40, 1), (70, .32), (110, 0)):
                notes = [(57, velocity, .125, .32), (57, 110, .517, .23)]
                slot, = allocate(device, notes, 120, rate, .1)
                _, second = slot
                self.assertEqual(second.start, 11400 if rate == 44100 else 12408)
                _, _, gate, volume = control_buffer(slot, rate, .1)
                start = second.start + gate[second.start:].argmax()
                self.assertAlmostEqual(start-second.start, rate*delay_ms/1000, delta=2)
                self.assertEqual(volume[start], 1)
