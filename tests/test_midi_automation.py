"""Arrangement envelopes sampled by MIDI effects in the beat domain."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import automation
from ableton2dawdreamer.midi_devices import parse_midi
from ableton2dawdreamer.runtime import macros
from ableton2dawdreamer.runtime.midi import apply_midi
from tests.live_set_xml import FIXTURES, read, set_value
from tests.test_automation import automate
from tests.test_device_routing import moved_project
from tests.test_racks import bind
from tests.test_render import render_cli


def moving(name, tag, *lanes):
    path = {"Note Echo": "midi/Note Echo Render", "Scale": "midi/Expanded Recorded 120"}.get(name, "devices/"+name)
    track = next(t for t in read(FIXTURES/(path+".als")).iter("MidiTrack") if t.find(".//"+tag) is not None)
    dev = track.find(".//"+tag)
    for field, event, *points in lanes:
        node = dev
        if name == "Note Echo":
            node = next(p for p in dev.findall("ParameterList/ParameterList/*") if p.find("Name").get("Value") == field)
            field = "Timeable"
        automate(track, node, field, event, *points)
    lanes = automation(track)[dev]
    return dict(parse_midi(dev, 120, automation=lanes), automation=lanes)


class MidiAutomationTests(unittest.TestCase):
    def test_bypass_then_curved_pitch_in_moved_project(self):
        tree = read(FIXTURES/"devices/Pitch.als")
        track, device = tree.find(".//MidiTrack"), tree.find(".//MidiPitcher")
        set_value(device, "On", False)
        automate(track, device, "On", "BoolEvent", (-1, False), (2, True))
        automate(track, device, "Pitch", "FloatEvent", (-1, 0), (2, 0), (4, 16))
        events = track.findall("AutomationEnvelopes/Envelopes/*/Automation/Events/FloatEvent")
        events[1].attrib.update(CurveControl1Y="1", CurveControl2Y="0.6666666667")
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/"source").mkdir()
        project, song = moved_project(folder, tree)
        track = song["tracks"][0]
        self.assertEqual([n[0] for n in apply_midi(track["notes"], track["midi"], 120)], [69, 81])
        for rate in (44100, 48000):
            render_cli(project, folder/"out.wav", rate, cwd=folder)
            audio = sf.read(folder/"out.wav")[0][:, 0]
            for beat, expected in ((1, 440), (3, 880)):
                start = int(rate*(beat/2+.02))
                spectrum = abs(np.fft.rfft(audio[start:start+rate//5]))
                self.assertEqual(5*np.argmax(spectrum), expected)

    def test_chord_slots_scale_random_and_release(self):
        notes = [(60, 80, 0, .5, 60), (60, 80, 1, .5, 60)]
        chord = moving("Chord", "MidiChord", ("Shift1", "FloatEvent", (-1, 0), (1, 3)),
                       ("Shift6", "FloatEvent", (-1, 0), (1, 12)),
                       ("Velocity6", "FloatEvent", (-1, 1), (1, .5)))
        self.assertEqual([(p, v) for p, v, *_ in apply_midi(notes, [chord], 120)],
                         [(60, 80), (67, 80), (60, 80), (63, 80), (67, 80), (72, 40)])
        scale = moving("Scale", "MidiScale", ("Base", "FloatEvent", (-1, 0), (1, 0)),
                       ("Transpose", "FloatEvent", (-1, 0), (1, 0)),
                       ("Mapping.0", "FloatEvent", (-1, -1), (1, 1)))
        self.assertEqual(apply_midi(notes, [scale], 120), [(61, 80, 1, .5)])
        random = moving("Random", "MidiRandom", ("Sign", "EnumEvent", (-1, 0), (1, 1)))
        self.assertEqual([n[0] for n in apply_midi(notes, [random], 120)], [60, 58])
        velocity = moving("Velocity", "MidiVelocity", ("Operation", "EnumEvent", (-1, 2), (2, 2)),
                          ("Mode", "EnumEvent", (-1, 2), (2, 2)), ("MaxOut", "FloatEvent", (-1, 20), (2, 100)))
        self.assertEqual(apply_midi(notes, [velocity], 120, include_release_velocity=True),
                         [(60, 20, 0, .5, 40), (60, 60, 1, .5, 80)])

    # Live 12.4.17 Arrangement recordings from a paired Post FX MIDI track.
    def test_live_synced_clock_and_pending_gates(self):
        arp = moving("Arpeggiator", "MidiArpeggiator",
                     ("SyncedRate", "FloatEvent", (-1, 8), (4.2, 8), (4.2, 6)))
        chord = [(p, 100, 1, 8, 69) for p in (60, 64, 67)]
        length = moving("Note Length", "MidiNoteLength",
                        ("TimeLength", "FloatEvent", (-1, 50), (1, 50), (9, 600)))
        series = [(60+i, 100, 1+i/2, .28, 69) for i in range(17)]
        for rate, gate in ((44100, .276464), (48000, .274250)):
            notes = apply_midi(chord, [arp], 120, rate=rate)
            np.testing.assert_allclose([n[2:] for n in notes[5:9]],
                                       [(3.5, .25), (4, .2), (4.25, .125), (4.5, .125)])
            notes = apply_midi(series, [length], 120, rate=rate, include_release_velocity=True)
            self.assertAlmostEqual(notes[6][3], gate, delta=2/24000)
            self.assertEqual(notes[6][4], 64)

    def test_live_rate_ramp_crosses_triplet_boundary(self):
        arp = moving("Arpeggiator", "MidiArpeggiator",
                     ("SyncedRate", "FloatEvent", (-1, 6), (.4, 6), (9.125, 9)),
                     ("Gate", "FloatEvent", (-1, 112), (.4, 112), (9.125, 29)))
        chord = [(p, 100, .4375, 8) for p in (48, 55, 72)]
        for rate in (44100, 48000):
            notes = apply_midi(chord, [arp], 137, rate=rate)
            self.assertEqual(len(notes), 25)
            self.assertAlmostEqual(notes[12][2], 10/3)

    def test_live_free_clock_and_pitch_inside_feedback(self):
        arp = moving("Arpeggiator", "MidiArpeggiator", ("SyncState", "BoolEvent", (-1, False), (1, False)),
                     ("FreeRate", "FloatEvent", (-1, 95), (.5, 95), (9.25, 480)))
        echo = moving("Note Echo", "MxDeviceMidiEffect", ("Feedback", "FloatEvent", (-1, 29), (1, 29)),
                      ("Pitch", "FloatEvent", (-1, 1), (2.27, 1), (2.27, -1)))
        for rate, last in ((44100, 8.203283), (48000, 8.202200)):
            notes = apply_midi([(53, 100, 1.09375, 7.53125)], [arp], 96, rate=rate)
            self.assertEqual(len(notes), 25)
            np.testing.assert_allclose([notes[0][2], notes[-1][2]], [1.09377, last], atol=1.6/rate)
            notes = apply_midi([(60, 100, 1, .125)], [echo], 96, rate=rate)
            self.assertEqual([n[0] for n in notes[:7]], [61, 62, 63, 62, 61, 60, 59])

    def test_live_echo_pitch_at_rounding_boundaries(self):
        echo = moving("Note Echo", "MxDeviceMidiEffect", ("Feedback", "FloatEvent", (-1, 0), (1, 0)),
                      ("Pitch", "FloatEvent", (-1, -4), (1, -4), (9, 4)))
        pulses = [(60+2*i, 100, 1+i, .16) for i in range(8)]
        for rate, last in ((44100, 78), (48000, 77)):
            notes = apply_midi(pulses, [echo], 120, rate=rate)
            self.assertEqual([n[0] for n in notes], [57, 59, 62, 66, 68, 71, 75, last])

    def test_live_curve_and_velocity_clock(self):
        pitch = moving("Pitch", "MidiPitcher", ("Pitch", "FloatEvent", (-1, -12), (1, -12), (9, 12)))
        pitch["automation"]["semitones"][1].append([.25, .8, .8, .9])
        velocity = moving("Velocity", "MidiVelocity", ("Mode", "EnumEvent", (-1, 2), (1, 2)),
                          ("MaxOut", "FloatEvent", (-1, 20), (1, 20), (9, 100)))
        series = [(60+i, 100, 1+i/2, .28) for i in range(17)]
        for rate, middle in ((44100, 60), (48000, 59)):
            notes = apply_midi(series, [pitch], 120, rate=rate)
            self.assertEqual([n[0] for n in notes], [48, 53, 58, 61, 64, 66, 69, 71, 73, 75, 77, 79, 81, 82, 84, 86, 88])
            notes = apply_midi(series[::2], [velocity], 120, rate=rate)
            self.assertEqual([n[1] for n in notes[:8]], [20, 29, 39, 49, middle, 69, 79, 89])

    def test_length_sync_switch(self):
        length = moving("Note Length", "MidiNoteLength", ("SyncState", "BoolEvent", (-1, False), (1, True)),
                        ("SyncedLength", "FloatEvent", (-1, 9), (1, 9)))
        self.assertEqual([n[3] for n in apply_midi([(60, 80, 0, .1), (62, 80, 1, .1)], [length], 120)], [.3, 1])

    def test_fast_arp_subdivisions_stay_ordered_through_groove_change(self):
        arp = moving("Arpeggiator", "MidiArpeggiator", ("SyncedRate", "FloatEvent", (-1, 2), (2, 2)),
                     ("Groove", "EnumEvent", (-1, 1), (.75, 0)))
        arp["swing_amount"] = 1
        notes = apply_midi([(60, 100, 0, 2)], [arp], 120)
        self.assertTrue(all(a[2] < b[2] for a, b in zip(notes, notes[1:])))
        self.assertTrue(all(n[3] > 0 for n in notes))
        self.assertAlmostEqual(notes[8][2], 2/3)
        self.assertEqual(notes[-1][2], 2-1/16)

    def test_echo_feedback_can_leave_unity_and_change_rate(self):
        echo = moving("Note Echo", "MxDeviceMidiEffect", ("Pitch", "FloatEvent", (-1, 0), (2, 0)),
                      ("Feedback", "FloatEvent", (-1, 100), (.5, 100), (1, 0)),
                      ("Delay Mode", "EnumEvent", (-1, 0), (.5, 1)),
                      ("Beat Division", "EnumEvent", (-1, 3), (2, 3)))
        self.assertEqual(apply_midi([(60, 90, 0, .25)], [echo], 120), [(60, 90, .5, .25), (60, 90, 1.5, .25)])

    def test_rack_macro_drives_pitch(self):
        tree = read(FIXTURES/"devices/Nested Racks.als")
        rack = tree.find(".//InstrumentGroupDevice")
        del rack.find("Branches")[1:]  # Only the synth chain uses Pitch.
        bind(rack.find(".//MidiPitcher"), "Pitch", 0, -12, 12)
        automate(tree.find(".//MidiTrack"), rack, "MacroControls.0", "FloatEvent", (-1, 0), (2, 127))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/"source").mkdir()
        _, song = moved_project(folder, tree)
        midi = macros.prepare(song)["tracks"][0]["instrument"]["chains"][0]["midi"]
        self.assertEqual([n[0] for n in apply_midi([(60, 80, i, .5) for i in range(3)], midi, 120)], [48, 60, 72])

    def test_lfo_remote_reaches_the_note_scheduler(self):
        from tests.test_modulators import LFO, modulator
        from ableton2dawdreamer.runtime import modulators

        tree = read(FIXTURES/"devices/Pitch.als")
        devices = tree.find(".//MidiTrack/DeviceChain/DeviceChain/Devices")
        set_value(devices[0], "Pitch/LomId", 903)
        devices.append(modulator("LFO", 7, LFO))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/"source").mkdir()
        _, song = moved_project(folder, tree)
        for rate in (44100, 48000):
            track = modulators.prepare(song, rate, rate*2, None)["tracks"][0]
            notes = apply_midi(track["notes"], track["midi"], 120)
            self.assertEqual([n[0] for n in notes], [71, 67])

    def test_hold_and_latch_stop_between_attacks(self):
        for name, tag, switch in (("Arpeggiator", "MidiArpeggiator", "Hold"),
                                  ("Note Length", "MidiNoteLength", "Latch")):
            device = moving(name, tag, (switch, "BoolEvent", (-1, True), (1.25, False)))
            notes = apply_midi([(60, 80, 0, .25)], [device], 120, end_beat=3)
            self.assertEqual(notes[-1][2]+notes[-1][3], 1.25)
        with self.assertRaisesRegex(ValueError, "MidiArpeggiator/FreeRate"):
            moving("Arpeggiator", "MidiArpeggiator", ("FreeRate", "FloatEvent", (-1, 40), (1, 0)))
