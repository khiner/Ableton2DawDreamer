"""Saved Live 12 XML probes and exact beat-domain scheduler regressions."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ableton2dawdreamer.live_xml import ArrangementClip
from ableton2dawdreamer.convert import ConversionError, clip_notes, parse
from ableton2dawdreamer.midi_devices import TYPES, parse_midi
from ableton2dawdreamer.runtime.midi import apply_midi
from ableton2dawdreamer.runtime.performance import pedal_releases, sustain
from tests import FIXTURES
from tests.live_set_xml import read, save
from tests.measure_midi import midi, seeded


def probe(name, **settings):
    devices = read(FIXTURES / "devices" / f"{name}.als").findall(
        ".//MidiTrack/DeviceChain/DeviceChain/Devices/*")
    dev = next(d for d in devices if d.tag in TYPES)
    for key, value in settings.items():
        dev.find(key + "/Manual").set("Value", str(value))
    return parse_midi(dev, 120)


class MidiTests(unittest.TestCase):
    def test_pedal_threshold_restrike_and_key_up_order(self):
        # Live processes a key-up at beat 1 before the simultaneous pedal press.
        points = [(0, 63/127), (1, 63/127), (1, 64/127), (3, 1), (3, 0), (4, 0), (4, 1)]
        notes = [(60, 90, 0, 1), (64, 70, 0, 1.5, 22), (62, 80, 1, .5),
                 (64, 80, 2, .5), (60, 90, 4, .25)]
        for rate in (44100, 48000):
            edges = pedal_releases(points, rate, 120, 5)
            held = sustain(notes, edges, rate/2)
            self.assertEqual([n[3] for n in held], [1, 2, 2, 1, 1])
            self.assertEqual(held[1][4], 22)
            # A descending 96 BPM sweep releases below 64, on the next MIDI update.
            ramp = pedal_releases([(0, 0), (.4, 1), (2.842, 0)], rate, 96, 4)
            self.assertEqual(ramp[-1], {44100: 44425, 48000: 48400}[rate])

    def test_live_post_fx_corpus(self):
        recordings = (
            ("Recorded 120", 11, {}),
            ("Expanded Recorded 120", 5, dict(release=True)),
            ("Scale Devices Recorded", 9, {}),
            ("MIDI Performance Recorded 120", 8, dict(velocity_tolerance=.004)),
        )
        for name, count, options in recordings:
            with self.subTest(recording=name):
                report = midi(FIXTURES / "midi" / f"{name}.als", **options)
                self.assertEqual(len(report), count)
                for case, result in report.items():
                    with self.subTest(case=case):
                        self.assertGreater(result["recorded"], 0)
                        self.assertTrue(result["passed"], result["differences"][:3])

    def test_live_seeded_velocity_pitch_and_chord_distributions(self):
        report = seeded(FIXTURES / "midi" / "Seeded Recorded 120.als")
        for name in ("Seeded velocity", "Seeded pitch", "Seeded chord"):
            with self.subTest(name=name):
                self.assertTrue(report[name]["passed"], report[name])

    def test_clip_scale_metadata_depends_on_active_consumer(self):
        document = read(FIXTURES / "devices" / "Pitch.als")
        clip = document.find(".//MidiTrack/DeviceChain/MainSequencer/ClipTimeable"
                             "/ArrangerAutomation/Events/MidiClip")
        for event in clip.findall(".//MidiNoteEvent"):
            event.set("OffVelocity", "64")
        clip.find("IsInKey").set("Value", "true")
        clip.find("ScaleInformation/Root").set("Value", "2")
        scale_id = clip.find("ScaleInformation/Name")
        pitch = document.find(".//MidiPitcher")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "Scale test.als"

            def notes():
                save(document, path)
                return parse(path)["tracks"][0]["notes"]

            self.assertTrue(all(len(note) == 4 for note in notes()))
            pitch.find("UseCurrentScale/Manual").set("Value", "true")
            first = notes()[0]
            self.assertEqual(first[4:], (64.0, (2, (0, 2, 4, 5, 7, 9, 11))))
            scale_id.set("Value", "1")
            self.assertEqual(notes()[0][5], (2, (0, 2, 3, 5, 7, 8, 10)))
            scale_id.set("Value", "999")
            with self.assertRaisesRegex(ConversionError, "unsupported clip scale ID"):
                notes()
            clip.find("IsInKey").set("Value", "false")
            self.assertTrue(all(len(note) == 4 for note in notes()))

    def test_release_velocity_survives_retrigger_and_transforms_independently(self):
        notes = [(60, 90, 0, 2, 40), (60, 100, 1, 2, 80)]
        devices = [dict(type="note_length", beats=2, gate=1),
                   dict(type="velocity", mode="fixed", operation="release",
                        lowest=0, range=127, low=1, high=55)]
        self.assertEqual(apply_midi(notes, devices, 120, include_release_velocity=True),
                         [(60, 90, 0, 1, 55), (60, 100, 1, 2, 55)])

    def test_degree_chord_strum_feeds_chord_trigger_and_note_length(self):
        chord = probe("Chord", UseCurrentScale="true", ShiftScaleDegrees1=2,
                      ShiftScaleDegrees2=4, Strum=-125)
        arp = probe("Arpeggiator", Mode=14, SyncState="false", FreeRate=125)
        length = probe("Note Length", Mode="true", Balance=100, DecayTime=60000,
                       DecayKeyScale=0, TimeLength=125, Gate=100)
        notes = [(60, 90, 0, 0.75, 77, [0, [0, 2, 3, 5, 7, 8, 10]])]
        strummed = apply_midi(notes, [chord], 120, include_release_velocity=True)
        self.assertEqual([n[0] for n in strummed], [67, 63, 60])
        self.assertEqual([n[2] for n in strummed], [0, 0.25, 0.5])
        transformed = apply_midi(notes, [chord, arp, length], 120)
        # Arpeggiator generates note-offs at velocity 64, used here by Note Length.
        self.assertEqual(transformed[0], (67, 64, 0.125, 0.25))
        self.assertEqual({n[0] for n in transformed if n[2] == 0.625}, {60, 63, 67})

    def test_fractional_velocity_survives_until_scheduling(self):
        chord = probe("Chord", Velocity1=0.5)
        velocity = probe("Velocity", MinOut=1, MaxOut=127, Lowest=27, Range=2)
        inputs = [(60, 55, 0, 1)]
        raw = apply_midi(inputs, [chord], 120, quantize_velocity=False)
        self.assertEqual(raw[1][1], 27.5)
        self.assertEqual(apply_midi(inputs, [chord], 120)[1][1], 28)
        self.assertEqual(apply_midi(inputs, [chord, velocity], 120)[1][1], 33)

    def test_chord_strum_drops_voice_with_no_representable_note_off(self):
        chord = dict(type="chord", strum_ms=125, voices=[(4, 0.5)])
        tiny = (60, 91, 3.0, math.nextafter(0.25, math.inf), 37)
        smallest_duration = math.ulp(3.25)
        length = 0.25 + smallest_duration
        options = dict(quantize_velocity=False, include_release_velocity=True)
        with self.subTest("collapsed voice among valid voices"):
            inputs = [(67, 99, 3.0, length, 88), tiny, (65, 81, 3.0, length, 0)]
            self.assertEqual(apply_midi(inputs, [chord], 120, **options),
                             [(67, 99, 3.0, length, 88), (60, 91, 3.0, 0.25, 37),
                              (65, 81, 3.0, length, 0), (71, 49.5, 3.25, smallest_duration, 88),
                              (69, 40.5, 3.25, smallest_duration, 0)])
        with self.subTest("representable voice shares the collapsed attack"):
            inputs = [tiny, (60, 99, 3.0, length, 88)]
            self.assertEqual(apply_midi(inputs, [chord], 120, **options),
                             [(60, 91, 3.0, 0.25, 37), (64, 49.5, 3.25, smallest_duration, 88)])

    def test_random_continues_through_clip_loop(self):
        clip = read(FIXTURES / "devices" / "Random.als").find(".//ArrangerAutomation/Events/MidiClip")
        for key, val in [("Loop/LoopOn", "true"), ("Loop/LoopEnd", 1), ("CurrentEnd", 5)]:
            clip.find(key).set("Value", str(val))
        notes = apply_midi(clip_notes(ArrangementClip(clip)), [probe("Random")], 120)
        self.assertEqual(notes, [(69, 100, 1, 0.5), (71, 100, 2, 0.5),
                                 (73, 100, 3, 0.5), (69, 100, 4, 0.5)])



if __name__ == "__main__":
    unittest.main()
