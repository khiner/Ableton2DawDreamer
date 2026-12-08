"""Instrument profile, portable sample binding and audible voice regression tests."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert, parse
from ableton2dawdreamer.instruments import parse_instrument
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
from tests.measure_operator_release import measure
from tests.test_conversion import read_live_set, write_live_set
from tests.test_render import render_cli

ROOT = Path(__file__).resolve().parent.parent
TAGS = {"Operator": "Operator", "Drift": "Drift", "Simpler": "OriginalSimpler", "Drum Sampler": "DrumCell"}


def fixture(name, folder="devices"):
    path = FIXTURES / folder / (name + ".als")
    return read_live_set(path).find(".//MidiTrack/DeviceChain/DeviceChain/Devices/" + TAGS[name]), path


class InstrumentTests(unittest.TestCase):
    def test_saved_profiles_and_neighboring_rejections(self):
        for name in TAGS:
            with self.subTest(name=name):
                xml, path = fixture(name)
                device = parse_instrument(xml, path, 120)
                if "sample" in device:
                    self.assertTrue(Path(device["sample"]).is_absolute())
                xml, path = fixture(name, "negative")
                with self.assertRaises(ValueError):
                    parse_instrument(xml, path, 120)
        self.assertIsNone(parse_instrument(ET.Element("Unknown"), ROOT, 120))

    def test_drum_gate_and_pan_on_a_short_note(self):
        rate = 48000
        song = parse(FIXTURES / "devices/Drum Sampler.als")
        track, = song["tracks"]
        song["end"] = .8
        track["notes"] = [(60, 100, 0, .1)]
        controls = track["instrument"]["controls"]
        controls["decay"] = .02
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "drum.wav"
            render(song, output, rate, tail=0)
            trigger, _ = sf.read(output)
            controls.update(drumGate=1, drumPan=-1)
            render(song, output, rate, tail=0)
            gated, _ = sf.read(output)
        self.assertGreater(np.max(np.abs(gated[:rate // 20, 0])), .01)
        self.assertLess(np.max(np.abs(gated[:, 1])), 1e-7)
        after_note_off = slice(rate // 10, rate // 5)
        self.assertGreater(np.max(np.abs(trigger[after_note_off])), .001)
        self.assertLess(np.max(np.abs(gated[after_note_off])), 1e-7)

    def test_relocated_sample_projects_match_live_captures(self):
        for name in ("Simpler", "Drum Sampler"):
            xml, path = fixture(name)
            device = parse_instrument(xml, path, 120)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                tree = read_live_set(path)
                dev = tree.find(".//MidiTrack/DeviceChain/DeviceChain/Devices/" + TAGS[name])
                ref = dev.find(".//SampleRef/FileRef")
                asset = folder / "original.wav"
                shutil.copy(device["sample"], asset)
                if name == "Simpler":
                    shutil.copy(device["sample"] + ".asd", str(asset) + ".asd")
                ref.find("Path").set("Value", str(asset))
                ref.find("RelativePath").set("Value", asset.name)
                source = folder / "source.als"
                write_live_set(tree, source)
                original = folder / "project"
                convert(source, original)
                relocated = folder / "moved project"
                original.rename(relocated)
                asset.unlink()
                Path(str(asset) + ".asd").unlink(missing_ok=True)
                source.unlink()
                song = json.loads((relocated / "arrangement.json").read_text())
                self.assertFalse(Path(song["tracks"][0]["instrument"]["sample"]).is_absolute())
                for rate in (44100, 48000):
                    output = folder / "mix.wav"
                    render_cli(relocated, output, rate)
                    live = sf.read(FIXTURES / "audio" / str(rate) / (name + ".aif"))[0]
                    actual = sf.read(output)[0][rate // 2 : rate // 2 + len(live)]
                    for c in (0, 1):
                        x, y = live[:, c], actual[:, c]
                        self.assertGreater(np.corrcoef(x, y)[0, 1], 0.995)
                        self.assertLess(abs(20 * np.log10(np.linalg.norm(x) / np.linalg.norm(y))), 0.1)

    def test_operator_occupied_release_voices_in_live_fixture(self):
        path = FIXTURES / "instrument_probes/Operator Release Voices.als"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            project = root / "release"
            convert(path, project)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    output = root / "release.wav"
                    render_cli(project, output, rate)
                    ref = measure(rate)
                    actual = measure(rate, output)
                    early = np.array(actual["release_with_seventh"])
                    control = np.array(actual["release_without_seventh"])
                    self.assertLess(early[0] / control[0], 0.1)
                    for window in ref:
                        np.testing.assert_allclose(actual[window], ref[window], atol=2e-6, rtol=.012)
