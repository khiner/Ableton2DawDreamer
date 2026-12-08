import gzip
import json
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from xml.etree import ElementTree as ET

from ableton2dawdreamer.convert import ConversionError, clip_controller_lanes, convert, parse
from tests import FIXTURES

EXAMPLE = Path(__file__).parent.parent / "examples" / "Sine Send.als"


def read_live_set(path):
    return ET.fromstring(gzip.decompress(path.read_bytes()))


def write_live_set(tree, path):
    """Write a temporary Set with its XML paths preserved."""
    path.write_bytes(gzip.compress(ET.tostring(tree)))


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
        self.assertEqual(clip_controller_lanes(track, clip)["opHostPitchBend"],
                         [[3, .25], [3.5, .5], [3.5, 0], [4.5, .5]])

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
