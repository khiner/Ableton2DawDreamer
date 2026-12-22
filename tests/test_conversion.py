import gzip
import json
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from xml.etree import ElementTree as ET

from ableton2dawdreamer.live_xml import ArrangementClip
from ableton2dawdreamer.convert import ConversionError, add_controller_lanes, clip_notes, convert, midi_targets, parse
from ableton2dawdreamer.runtime.routing import MidiRouting
from ableton2dawdreamer.grooves import groove_pool
from tests import FIXTURES
from tests.live_set_xml import clip_envelope, field, read as read_live_set, set_value

EXAMPLE = Path(__file__).parent.parent / "examples" / "Sine Send.als"


def write_live_set(tree, path):
    """Write a temporary Set with its XML paths preserved."""
    path.write_bytes(gzip.compress(ET.tostring(tree)))


def example_midi(*, groove=False, loop=False):
    tree = read_live_set(EXAMPLE)
    clip = tree.find(".//MidiTrack//ArrangerAutomation/Events/MidiClip")
    if groove:
        set_value(clip, "GrooveSettings/GrooveId", tree.find(".//Grooves/Groove").get("Id"))
    if loop:
        set_value(clip, "Loop/LoopOn", True)
        set_value(clip, "Loop/LoopEnd", 1)
    return tree, clip


class ArrangementTests(unittest.TestCase):
    def test_live_set(self):
        song = parse(EXAMPLE)
        self.assertEqual(song["tempo"], 120)
        self.assertEqual(song["end"], 5)
        self.assertEqual(len(song["returns"]), 1)
        for track, pitch in zip(song["tracks"], (69, 76), strict=True):
            self.assertEqual(track["notes"], [(pitch, 100, 1, 0.5), (pitch, 60, 3, 0.5)])
            self.assertEqual([fx["kind"] for fx in track["effects"]], ["utility"])
            self.assertEqual(track["sends"], {song["returns"][0]["id"]: 0.5})

    def test_reject_variable_arrangement_tempo(self):
        tree = read_live_set(EXAMPLE)
        main = tree.find("./LiveSet/MainTrack")
        target = main.find("DeviceChain/Mixer/Tempo/AutomationTarget").get("Id")
        envelope = next(
            item for item in main.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope")
            if item.find("EnvelopeTarget/PointeeId").get("Value") == target
        )
        ET.SubElement(envelope.find("Automation/Events"), "FloatEvent", Time="2", Value="110")
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "variable tempo.als"
            write_live_set(tree, source)
            with self.assertRaisesRegex(ConversionError, "automation requires a fixed tempo"):
                convert(source, Path(temp) / "project")

    def test_groove_pool_matches_recorded_note_endpoints(self):
        tree, clip = example_midi(groove=True)
        groove = tree.find(".//Grooves/Groove")
        note = clip.find(".//MidiNoteEvent")
        note.attrib.update(Time=".13", Duration=".15", Velocity="80", OffVelocity="31")
        for i, hit in enumerate(groove.findall(".//MidiNoteEvent")):
            hit.set("Time", str(i / 4 + (0, .05, -.05, .08)[i % 4]))
            hit.set("Velocity", str((60, 40, 80, 100)[i % 4]))
        # Recorded after the clip, before the instrument, in Live 12.4.17.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "Groove.als"
            for amount, q, timing, depth, velocity, attack, duration in (
                (100, 50, 50, 50, 54.11023, 1.209, .138),
                (100, 0, 50, -50, 64.37796, 1.143, .156),
                (50, 100, 100, -100, 67.40157, 1.275, .120),
            ):
                set_value(tree, ".//GlobalGrooveAmount", amount)
                for field, val in (("Quantization", q), ("Timing", timing), ("Velocity", depth)):
                    set_value(groove, field + "Amount", val)
                write_live_set(tree, source)
                result = parse(source)["tracks"][0]["notes"][0]
                self.assertEqual((result[0], result[4]), (69, 31))
                self.assertAlmostEqual(result[1], velocity, delta=.00002)
                self.assertAlmostEqual(result[2], attack)
                self.assertAlmostEqual(result[3], duration)
            set_value(groove, "Grid", 6)
            write_live_set(tree, source)
            with self.assertRaisesRegex(ConversionError, "Groove/Grid"):
                parse(source)

    def test_groove_timing_repeats_and_quantized_hits_retrigger(self):
        tree, clip = example_midi(groove=True, loop=True)
        groove = tree.find(".//Grooves/Groove")
        a, b = clip.findall(".//MidiNoteEvent")
        a.attrib.update(Time=".15", Duration=".375")
        b.attrib.update(Time=".54", Duration=".19")
        set_value(groove, "TimingAmount", 0)
        set_value(groove, "QuantizationAmount", 100)
        set_value(groove, "RandomAmount", 100)

        def notes(amount):
            return clip_notes(ArrangementClip(clip), grooves=groove_pool(tree.find("LiveSet"), amount))

        self.assertEqual(notes(0)[:2], [(69, 100, 1.25, .25), (69, 60, 1.5, .19)])
        hits = notes(100)
        self.assertNotEqual(hits[0][2], 1.25)
        self.assertAlmostEqual(hits[2][2] - hits[0][2], 1)
        self.assertAlmostEqual(notes(50)[0][2] - 1.25, (hits[0][2] - 1.25) / 4)
        b.set("Time", ".36")
        self.assertEqual(len(notes(0)), 4)

    def test_zero_gate_keeps_the_attack_for_one_replay_sample(self):
        _, clip = example_midi()
        first = clip.find('.//MidiNoteEvent')
        first.set('Duration', '0')
        notes = clip_notes(ArrangementClip(clip))
        self.assertEqual(notes, [(69, 100, 1, 0), (69, 60, 3, .5)])
        track = dict(id='lead', notes=notes)
        for rate in (44100, 48000):
            routing = MidiRouting([track], 120, 5, rate)
            events, _ = routing.tap(dict(track='lead', tap='PreFxOut'))
            self.assertAlmostEqual(events[0][3] * rate / 2, 1)
            self.assertEqual(events[1], notes[1])
        self.assertEqual(notes[0][3], 0)
        for invalid in ('-0.1', 'nan', 'inf'):
            first.set('Duration', invalid)
            with self.assertRaisesRegex(ValueError, 'invalid MIDI event'):
                clip_notes(ArrangementClip(clip))

    def test_pickup_trim_and_loop_releases(self):
        _, clip = example_midi()
        for path, val in (("LoopStart", 1), ("LoopEnd", 2), ("StartRelative", -1), ("LoopOn", True)):
            set_value(clip, "Loop/" + path, val)
        pickup, repeated = clip.findall(".//MidiNoteEvent")
        pickup.attrib.update(Time=".25", Duration="1.8")
        repeated.attrib.update(Time="1.5", Duration=".9")
        # Use separate lanes so the repeated note doesn't retrigger the pickup.
        lane = clip.find("Notes/KeyTracks/KeyTrack")
        lane.find("Notes").remove(repeated)
        other = ET.SubElement(clip.find("Notes/KeyTracks"), "KeyTrack")
        ET.SubElement(other, "MidiKey", Value="70")
        ET.SubElement(other, "Notes").append(repeated)
        wrapped = [(70, 60, t, .5) for t in (2.5, 3.5, 4.5)]
        self.assertEqual(clip_notes(ArrangementClip(clip)), [(69, 100, 1.25, 3.75), *wrapped])
        pickup.set("Duration", "1.75")
        self.assertEqual(clip_notes(ArrangementClip(clip))[0][3], 1.75)
        set_value(clip, "Loop/StartRelative", .75)
        self.assertEqual(clip_notes(ArrangementClip(clip)), [(70, 60, 1.75, .5), (70, 60, 2.75, .5),
                                           (70, 60, 3.75, .5), (70, 60, 4.75, .25)])

    def test_clip_seed_replays_a_take_and_rerolls_each_pass(self):
        _, clip = example_midi(loop=True)
        set_value(clip, "CurrentEnd", 513)
        a, b = clip.findall(".//MidiNoteEvent")
        a.attrib.update(Probability=".5", VelocityDeviation="40")
        b.attrib.update(Time=".5", Probability="0")
        notes = clip_notes(ArrangementClip(clip), seed=43)
        self.assertEqual(notes, clip_notes(ArrangementClip(clip), seed=43))
        self.assertNotEqual(notes, clip_notes(ArrangementClip(clip), seed=44))
        self.assertTrue(210 < len(notes) < 302)
        self.assertTrue(all(t.is_integer() and 100 <= v <= 127 for _, v, t, _ in notes))
        self.assertAlmostEqual(sum(n[1] for n in notes) / len(notes), 113.5, delta=2)
        a.attrib.update(Probability="1", VelocityDeviation="-120")
        self.assertTrue(all(1 <= n[1] <= 100 for n in clip_notes(ArrangementClip(clip))))

    def test_group_chance_replaces_individual_draws_each_loop(self):
        _, clip = example_midi(loop=True)
        set_value(clip, "CurrentEnd", 257)
        first, second = clip.findall(".//MidiNoteEvent")
        first.set("Probability", "0")
        second.set("Time", ".5")
        group = ET.SubElement(clip.find("Notes/NoteProbabilityGroups"), "NoteProbabilityGroup")
        field(group, "GroupType", 0)
        field(group, "Probability", .5)
        refs = ET.SubElement(group, "Notes")
        for note in first, second:
            ET.SubElement(refs, "NoteId", NoteId=note.get("NoteId"))
        both = clip_notes(ArrangementClip(clip), seed=13)
        self.assertTrue(200 < len(both) < 310)
        self.assertEqual([n[2]+.5 for n in both[::2]], [n[2] for n in both[1::2]])
        set_value(group, "GroupType", 1)
        set_value(group, "Probability", 1)
        one = clip_notes(ArrangementClip(clip), seed=13)
        self.assertEqual(one, clip_notes(ArrangementClip(clip), seed=13))
        self.assertEqual([int(n[2]) for n in one], list(range(1, 257)))
        self.assertTrue(100 < sum(n[2].is_integer() for n in one) < 155)
        set_value(group, "Probability", 0)
        self.assertEqual(clip_notes(ArrangementClip(clip)), [])
        refs[0].set("NoteId", "999")
        with self.assertRaisesRegex(ValueError, "probability group member"):
            clip_notes(ArrangementClip(clip))

    def test_bend_curve_with_independent_pickup_and_wrap(self):
        tree, clip = example_midi(loop=True)
        target = tree.find(".//MidiTrack//ControllerTargets.0").get("Id")
        events = clip_envelope(clip, target, [(0, 0), (.5, 0), (1.5, 4096), (2, 4096)],
                               loop=(.5, 2, -.25))
        events[1].set("CurveControl1Y", "0")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bend.als"
            write_live_set(tree, path)
            lane = parse(path)["tracks"][0]["midi_controllers"]["pitch_bend"]
        # The eighth subdivision has x=.5 and y=.3125. Notes loop every beat.
        for time in (1.75, 3.25, 4.75):
            self.assertIn([time, .15625], lane)
        for time in (2.75, 4.25):
            self.assertEqual([v for t, v in lane if t == time], [.5, 0])
        set_value(clip, ".//LoopSlot/Value/Loop/LoopOn", False)
        ET.SubElement(events, "FloatEvent", Time="3", Value="-8192")
        held = ArrangementClip(clip).envelopes[target]["points"]
        self.assertEqual(held[-1], [2, 4096])

    def test_trimmed_looped_clip_controller_at_discontinuity(self):
        track = read_live_set(FIXTURES / "instrument_probes/Operator Pitch Bend.als").find(".//MidiTrack")
        clip = track.find(".//ArrangerAutomation/Events/MidiClip")
        for path, val in (("CurrentStart", 3), ("CurrentEnd", 4.5), ("Loop/LoopStart", 0),
                          ("Loop/LoopEnd", 1), ("Loop/StartRelative", .5), ("Loop/LoopOn", "true")):
            clip.find(path).set("Value", str(val))
        events = clip.find("Envelopes/Envelopes/*/Automation/Events")
        events.clear()
        for time, level in ((0, 0), (1, 4096), (1, -8192)):
            ET.SubElement(events, "FloatEvent", Time=str(time), Value=str(level))
        item = {}
        kinds = {"operator_fm"}
        clip = ArrangementClip(clip)
        lanes = clip.sequencer_lanes(midi_targets(track, kinds))
        add_controller_lanes(item, clip, lanes, kinds)
        self.assertEqual(item["midi_controllers"]["pitch_bend"],
                         [[0, 0], [3, 0], [3, .25], [3.5, .5], [3.5, 0], [4.5, .5]])

    def test_reject_invalid_detector_graph_before_publishing(self):
        fixture = FIXTURES / "sets/Compressor Track Sidechain.als"
        tree = read_live_set(fixture)
        program = next(t for t in tree.findall(".//Tracks/MidiTrack")
                       if t.find(".//Devices/Compressor2") is not None)
        route = program.find(".//Devices/Compressor2/SideChain/RoutedInput/Routable/Target")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "test.als"
            output = Path(directory) / "result"
            for track_id, message in (("9876543", "missing sidechain source"),
                                      (program.get("Id"), "sidechain routing cycle")):
                with self.subTest(track_id=track_id):
                    route.set("Value", f"AudioIn/Track.{track_id}/PostFxOut")
                    write_live_set(tree, source)
                    with self.assertRaisesRegex(ConversionError, message):
                        convert(source, output)
                    self.assertFalse(output.exists())

    def test_all_active_device_errors_identify_tracks(self):
        tree = read_live_set(EXAMPLE)
        for track in tree.findall(".//Tracks/MidiTrack"):
            track.find("DeviceChain/DeviceChain/Devices/Operator").tag = "UnknownSynth"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "invalid.als"
            write_live_set(tree, source)
            output = Path(temp) / "project"
            with self.assertRaises(ConversionError) as caught:
                convert(source, output)
            for name in ("Sine A", "Sine E"):
                self.assertIn(f"{name}, UnknownSynth", str(caught.exception))
            self.assertFalse(output.exists())

    def test_same_name_samples_resolve_by_content(self):
        examples = EXAMPLE.parent
        tree = read_live_set(examples / "Four Voices.als")
        refs = tree.findall(
            ".//Tracks/MidiTrack/DeviceChain/DeviceChain/Devices//SampleRef/FileRef/RelativePath"
        )
        self.assertEqual(len(refs), 2)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for index, ref in enumerate(refs):
                source = examples / ref.attrib["Value"]
                local = Path(str(index)) / "same.wav"
                (folder / local).parent.mkdir()
                shutil.copyfile(source, folder / local)
                if source.name == "Glass.wav":
                    shutil.copyfile(source.with_suffix(".wav.asd"), folder / local.with_suffix(".wav.asd"))
                ref.set("Value", local.as_posix())
            path = folder / "sample-test.als"
            write_live_set(tree, path)
            output = folder / "project"
            convert(path, output)
            self.assertEqual(len(list((output / "samples").iterdir())), 2)
            shutil.copyfile(folder / "0/same.wav", folder / "1/same.wav")
            output = folder / "duplicate"
            convert(path, output)
            self.assertEqual(len(list((output / "samples").iterdir())), 1)
            manifest = json.loads((output / "arrangement.json").read_text())
            self.assertEqual(
                {t["instrument"]["sample"] for t in manifest["tracks"] if "sample" in t["instrument"]},
                {p.relative_to(output).as_posix() for p in (output / "samples").iterdir()},
            )
            (folder / "1/same.wav").unlink()
            with self.assertRaisesRegex(ConversionError, "missing sample"):
                convert(path, folder / "missing")
            self.assertFalse((folder / "missing").exists())

    def test_interrupted_project_write(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "project"
            with mock.patch("ableton2dawdreamer.convert.shutil.copytree", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    convert(EXAMPLE, output)
            self.assertEqual(list(Path(temp).iterdir()), [])
            output.mkdir()
            with self.assertRaises(FileExistsError):
                convert(EXAMPLE, output)


if __name__ == "__main__":
    unittest.main()
