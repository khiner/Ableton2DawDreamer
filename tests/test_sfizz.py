"""Authored fixtures for sfizz state, Live extraction and optional native rendering."""

import base64
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf

from ableton2dawdreamer.live_xml import ArrangementClip
from ableton2dawdreamer.convert import ConversionError, DEVICES, add_controller_lanes, convert, midi_targets, parse
from ableton2dawdreamer.runtime.render import render
from ableton2dawdreamer.runtime.sfizz import controller_events, midi_schedule, project_component
from ableton2dawdreamer.runtime.sfizz_state import (MULTI_CLASS_ID, STATE_FORMAT, STEREO_CLASS_ID,
                                 parse_component, repath_component)
from ableton2dawdreamer.runtime.sfz_files import sfz_dependencies, validate_scala
from ableton2dawdreamer.sfizz_live import extract_sfizz_component
from tests import FIXTURES
from tests.live_set_xml import clip_envelope
from tests.test_conversion import read_live_set, write_live_set


def component(sfz="", scala="", version=5, *, volume=-12, frequency=445, cc=0.75):
    def string(value):
        data = value.encode("utf-8") + b"\0"
        return len(data).to_bytes(4, "little") + data

    result = struct.pack("<Q", version) + string(sfz) + struct.pack("<fiii", volume, 43, 0, 4096)
    if version >= 1:
        result += string(scala) + struct.pack("<iff", 60, frequency, 0.0)
    if version >= 3:
        result += struct.pack("<ii", 4, 2)
    if version >= 5:
        result += struct.pack("<iih", 7, 3, 1)
    if version >= 4:
        result += struct.pack("<i", -1)
    if version >= 2:
        result += struct.pack("<IHf", 1, 20, cc)
    return result


def live_device(state, class_id=STEREO_CLASS_ID):
    device = ET.Element("PluginDevice", Id="711")
    info = ET.SubElement(ET.SubElement(device, "PluginDesc"), "Vst3PluginInfo", Id="0")
    preset = ET.SubElement(ET.SubElement(info, "Preset"), "Vst3Preset", Id="0")
    for node in (info, preset):
        uid = ET.SubElement(node, "Uid")
        for field in range(4):
            raw = bytes.fromhex(class_id[field * 8:field * 8 + 8])
            value = int.from_bytes(raw, "big", signed=True)
            ET.SubElement(uid, f"Fields.{field}", Value=str(value))
        ET.SubElement(node, "DeviceType", Value="1")
    ET.SubElement(info, "Name", Value="sfizz")
    ET.SubElement(info, "NumAudioInputs", Value="0")
    ET.SubElement(info, "NumAudioOutputs", Value="1")
    ET.SubElement(preset, "ProcessorState").text = "\n" + state.hex(" ").upper() + "\n"
    ET.SubElement(preset, "ControllerState")
    return device


def _write_set(path, device):
    root = read_live_set(FIXTURES / "devices" / "Operator.als")
    prefix = "LiveSet/Tracks/MidiTrack/" + DEVICES
    devices = root.find(prefix.rstrip("/"))
    devices.remove(devices.find("Operator"))
    pitch = read_live_set(FIXTURES / "devices" / "Pitch.als").find(prefix + "MidiPitcher")
    pitch.find("Pitch/Manual").set("Value", "12")
    devices[:0] = [pitch, device]
    write_live_set(root, path)


def _sample_map(root, samples, region=""):
    sfz, wave = root / "maps/kit.sfz", root / "samples/tone.wav"
    sfz.parent.mkdir(parents=True)
    wave.parent.mkdir()
    sfz.write_text(f"<region> sample=../samples/tone.wav{region}\n")
    sf.write(wave, samples, 48000)
    return sfz, wave


def _converted_set(root, state):
    source, project = root / "source.als", root / "project"
    _write_set(source, live_device(state))
    convert(source, project)
    return project, json.loads((project / "arrangement.json").read_text())


class SfizzStateTests(unittest.TestCase):
    def test_round_trip_replaces_only_paths_in_each_native_version(self):
        for version in range(6):
            with self.subTest(version=version):
                old = component("/source/Føø.sfz", "/source/Scale ♯.scl", version)
                info = parse_component(old)
                self.assertEqual(info.version, version)
                self.assertEqual(info.sfz_path, "/source/Føø.sfz")
                self.assertEqual(info.scala_path, "/source/Scale ♯.scl" if version else "")
                self.assertEqual(info.live_quality, (4, 2) if version >= 3 else (2, 1))
                self.assertEqual(info.offline_quality, (7, 3) if version >= 5 else (10, 3))
                self.assertEqual(repath_component(old, "/out/kit.sfz"),
                                 component("/out/kit.sfz", "/source/Scale ♯.scl", version))
                self.assertEqual(repath_component(old, "map.sfz", ""), component("map.sfz", "", version))
        with self.assertRaisesRegex(ValueError, "no Scala path"):
            repath_component(component(version=0), "kit.sfz", "new.scl")

    def test_rejects_malformed_and_unknown_native_state(self):
        data = component("kit.sfz")
        for end in range(len(data)):
            with self.subTest(end=end), self.assertRaises(ValueError):
                parse_component(data[:end])
        for bad in (data + b"\0", b"\x06" + data[1:], data[:12] + b"\0" + data[13:]):
            with self.assertRaises(ValueError):
                parse_component(bad)

    def test_live_xml_identity_and_unsupported_state(self):
        data = component("map.sfz")
        self.assertEqual(extract_sfizz_component(live_device(data)), data)
        self.assertIsNone(extract_sfizz_component(live_device(data, "0" * 32)))
        with self.assertRaisesRegex(ValueError, "multi-output"):
            extract_sfizz_component(live_device(data, MULTI_CLASS_ID))
        device = live_device(data)
        preset = device.find("PluginDesc/Vst3PluginInfo/Preset/Vst3Preset")
        preset.find("ControllerState").text = "12"
        with self.assertRaisesRegex(ValueError, "controller state"):
            extract_sfizz_component(device)
        preset.find("ControllerState").text = ""
        ET.SubElement(preset, "MpeEnabled", Value="1")
        with self.assertRaisesRegex(ValueError, "MPE"):
            extract_sfizz_component(device)


class SfizzFileTests(unittest.TestCase):
    def test_includes_use_map_root_and_samples_keep_their_topology(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("maps/includes", "samples"):
                (root / folder).mkdir(parents=True)
            sample = root / "samples" / "hit with spaces.wav"
            sample.touch()
            sfz = root / "maps/kit.sfz"
            include = root / "maps/includes/layer.sfz"
            sfz.write_text('<control> default_path=../samples/\n#include "includes/layer.sfz"\n')
            include.write_text("<group> sample=hit with spaces.wav\n<region> key=60\n")
            expected = {"../samples/hit with spaces.wav": sample.resolve(), "includes/layer.sfz": include.resolve()}
            self.assertEqual(sfz_dependencies(sfz, root), expected)
            with self.assertRaisesRegex(ValueError, "escapes"):
                sfz_dependencies(sfz)
            state = {"format": STATE_FORMAT, "version": 5, "data": base64.b64encode(component()).decode()}
            patch = {"sfz": "maps/kit.sfz", "state": state,
                     "sfz_dependencies": {key: str(path) for key, path in expected.items()}}
            self.assertEqual(parse_component(project_component(patch, root)).sfz_path, str(sfz.resolve()))
            patch["sfz_dependencies"]["includes/wrong.sfz"] = patch["sfz_dependencies"].pop("includes/layer.sfz")
            with self.assertRaisesRegex(ValueError, "relative file layout"):
                project_component(patch, root)
            sample.unlink()
            sample.symlink_to(include)
            with self.assertRaisesRegex(ValueError, "symlink"):
                sfz_dependencies(sfz, root)

    def test_map_directory_prefix_and_scala_ratio_with_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "tone.wav"
            sample.touch()
            map_path = root / "map.sfz"
            for prefix in ("./", ".\\"):
                with self.subTest(prefix=prefix):
                    map_path.write_text(f"<control> default_path={prefix}\n<region> sample=tone.wav\n")
                    self.assertEqual(sfz_dependencies(map_path), {"tone.wav": sample.resolve()})
            scale = root / "scale.scl"
            scale.write_text("Octave\n1\n2/1 ! Octave.\n")
            validate_scala(scale)

    def test_rejects_unscannable_references(self):
        with tempfile.TemporaryDirectory() as directory:
            sfz = Path(directory) / "map.sfz"
            for text, issue in [("<region> sample=/abs/file.wav", "relative path"),
                                (r"<region> sample=C:\samples\file.wav", "relative path"),
                                ("<control> default_path=maps/\n<region> sample=../tone.wav", "relative path"),
                                ("#define $N path\n<region> sample=$N", "syntax"),
                                ('#include "map.sfz"', "dependency"),
                                ("<region> sample=*sine output=1", "routing")]:
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, issue):
                    sfz.write_text(text)
                    sfz_dependencies(sfz)

    def test_exports_from_set_outside_sample_library(self):
        from ableton2dawdreamer.portable import export

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "library"
            sfz, _ = _sample_map(library, [0.1] * 100)
            source = root / "song.als"
            _write_set(source, live_device(component(str(sfz))))
            output = root / "portable"
            export(source, output, asset_root=library, frames=48000)
            manifest = json.loads((output / "assets.json").read_text())
            self.assertEqual({f["path"] for f in manifest["files"].values()},
                             {"maps/kit.sfz", "samples/tone.wav"})

            standalone = root / "standalone"
            convert(source, standalone, asset_root=library)
            shutil.rmtree(library)
            arrangement = json.loads((standalone / "arrangement.json").read_text())
            patch = arrangement["tracks"][0]["instrument"]
            restored = parse_component(project_component(patch, standalone))
            self.assertEqual(Path(restored.sfz_path), (standalone / patch["sfz"]).resolve())

    def test_converter_copies_map_sample_and_tuning_and_scrubs_original_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sfz, sample = _sample_map(root, [0.1] * 100)
            scala = root / "tuning.scl"
            scala.write_text("One degree\n1\n2/1\n")
            source = root / "input.als"
            _write_set(source, live_device(component(str(sfz), str(scala))))
            output = root / "output"
            convert(source, output)
            text = (output / "arrangement.json").read_text()
            self.assertNotIn(str(root), text)
            patch = next(t["instrument"] for t in json.loads(text)["tracks"] if "instrument" in t)
            self.assertEqual(patch["kind"], "sfizz")
            self.assertEqual(parse_component(base64.b64decode(patch["state"]["data"])).sfz_path, "")
            sfz.unlink()
            sample.unlink()
            scala.unlink()
            output = output.rename(root / "relocated")
            restored = parse_component(project_component(patch, output))
            self.assertTrue(Path(restored.sfz_path).is_file())
            self.assertTrue(Path(restored.scala_path).is_file())
            invalid = live_device(component(str(sfz)))
            invalid.find(".//ControllerState").text = "A0"
            _write_set(source, invalid)
            with self.assertRaisesRegex(ConversionError, "controller state"):
                parse(source)


class SfizzMidiTests(unittest.TestCase):
    def lanes(self, track, clip, kind="sfizz"):
        item = {}
        clip = ArrangementClip(clip)
        lanes = clip.sequencer_lanes(midi_targets(track, {kind}))
        add_controller_lanes(item, clip, lanes, {kind})
        return item["midi_controllers"]

    def test_live_saved_bend_pressure_and_cc1_use_distinct_midi_messages(self):
        tree = read_live_set(FIXTURES / "instrument_probes/Operator MIDI Envelopes.als")
        track = tree.find(".//MidiTrack")
        clip = track.find(".//MidiClip")
        lanes = self.lanes(track, clip)
        self.assertEqual(lanes, self.lanes(track, clip, "operator_fm"))
        self.assertEqual(set(lanes), {"pitch_bend", "channel_pressure", "cc1"})
        kinds = {(message[0], len(message)) for _, message in controller_events(lanes, 120, 48000)}
        self.assertEqual(kinds, {(0xe0, 3), (0xd0, 2), (0xb0, 3)})

    def test_clip_controller_loops_preserve_discontinuities_and_saved_initial_state(self):
        track = ET.fromstring('''<MidiTrack><DeviceChain><MainSequencer><MidiControllers>
            <ControllerTargets.0 Id="500" /><ControllerTargets.3 Id="503" /><ControllerTargets.66 Id="566" />
            <ControllerTargets.6 Id="506" /><ControllerTargets.26 Id="526" />
            <ControllerTargets.121 Id="621" /><ControllerTargets.122 Id="622" /><ControllerTargets.130 Id="630" />
            </MidiControllers></MainSequencer></DeviceChain></MidiTrack>''')
        clip = ET.fromstring('''<MidiClip><CurrentStart Value="3" /><CurrentEnd Value="5.5" />
            <Loop><LoopStart Value="0" /><LoopEnd Value="1" /><StartRelative Value="0.25" />
            <LoopOn Value="true" /></Loop><Envelopes><Envelopes /></Envelopes></MidiClip>''')
        envelopes = clip.find("Envelopes/Envelopes")
        for target, first, second in ((500, 0, 4096), (503, 0, 127), (566, 127, 0),
                                      (506, 0, 127), (526, 0, 127), (621, 0, 127)):
            clip_envelope(clip, target, [(0, first), (.5, first), (.5, second)])
        lanes = self.lanes(track, clip)
        self.assertEqual(set(lanes), {"pitch_bend", "cc1", "cc4", "cc24", "cc64", "cc119"})
        self.assertEqual(lanes["cc64"][:7], [[3, 1], [3.25, 1], [3.25, 0], [3.75, 0],
                                              [3.75, 1], [4.25, 1], [4.25, 0]])
        messages = controller_events(lanes, 120, 48000)
        sustain = [pair for pair in messages if pair[1][:2] == b"\xb0\x40"]
        self.assertEqual(sustain[:3], [(72000, b"\xb0\x40\x7f"), (78000, b"\xb0\x40\0"),
                                      (90000, b"\xb0\x40\x7f")])
        for cc in (4, 24, 119):
            self.assertIn((78000, bytes((0xb0, cc, 127))), messages)
            self.assertIn((90000, bytes((0xb0, cc, 0))), messages)
        target = envelopes[-1].find("EnvelopeTarget/PointeeId")
        for reserved in (622, 630):
            target.set("Value", str(reserved))
            with self.assertRaisesRegex(ValueError, "unsupported clip envelope target"):
                self.lanes(track, clip)
        for label in ("cc120", "cc127", "cc131"):
            with self.assertRaisesRegex(ValueError, f"unsupported sfizz MIDI controller {label}"):
                controller_events({label: [[0, 1]]}, 120, 48000)

    def test_plain_clip_centers_previous_bend_but_holds_cc(self):
        clip = ArrangementClip(ET.fromstring('''<MidiClip><CurrentStart Value="4" /><CurrentEnd Value="8" />
            <Loop><LoopStart Value="0" /><LoopEnd Value="4" /><StartRelative Value="0" />
            <LoopOn Value="false" /></Loop></MidiClip>'''))
        item = {"midi_controllers": {"pitch_bend": [[0, 0], [3, -.75]], "cc1": [[2, .5]]}}
        add_controller_lanes(item, clip, {}, {"sfizz"})
        lanes = item["midi_controllers"]
        self.assertEqual(lanes["cc1"], [[2, .5]])
        self.assertEqual(lanes["pitch_bend"], [[0, 0], [3, -.75], [4, -.75], [4, 0]])
        self.assertEqual(controller_events(lanes, 120, 48000)[-1], (96000, b"\xe0\x00\x40"))

    def test_fractional_note_and_bend_reach_the_same_sample(self):
        from ableton2dawdreamer.runtime.racks import instrument_notes

        beat = 127.25 / 24000
        notes = instrument_notes({"kind": "sfizz"}, [(60, 62.9, beat, .2, 64)])
        events = controller_events({"pitch_bend": [[beat, .5]]}, 120, 48000)
        self.assertEqual(events, [(128, b"\xe0\x00\x60")])
        self.assertIn(b"\xe0\x00\x60\0\x90\x3c\x3e", midi_schedule(notes, 120, 48000, 128, events))
        ramp = controller_events({"pitch_bend": [[0, 0], [.008, -.5]]}, 120, 48000)
        self.assertEqual(ramp, [(0, b"\xe0\x00\x40"), (96, b"\xe0\x00\x30"), (192, b"\xe0\x00\x20")])

    def test_adjacent_same_pitch_notes_follow_note_off_at_rounded_tie(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                notes = [(60, 100, .1, .2, 64), (60, 100, .3, .2, 64)]
                data = midi_schedule(notes, 120, rate, 128)
                self.assertIn(b"\x80\x3c\x40\0\x90\x3c\x64", data)

    def test_controllers_precede_notes_without_reordering_subframe_note_events(self):
        notes = [(60, 100, 0, 127.75 / 24000, 27), (61, 100, 127.25 / 24000, .1, 31)]
        controllers = [(128, b"\xb0\x01\x7f"), (128, b"\xd0\x40")]
        data = midi_schedule(notes, 120, 48000, 128, controllers)
        self.assertIn(b"\xb0\x01\x7f\0\xd0\x40\0\x90\x3d\x64\x01\x80\x3c\x1b", data)

    def test_tail_and_explicit_frames_preserve_lookahead_on_held_source(self):
        from tests.test_mix_stems import fx, strip

        track = dict(strip("key"), notes=[[69, 100, 0, .39]], midi=[],
                     instrument={"kind": "sfizz"}, midi_controllers={"cc64": [[0, 1]]})
        gate = fx("gate", lookahead_ms=10, threshold=.44, attack=.01, release=.1, hold=1)
        song = dict(tempo=120, end=.4, tracks=[track], returns=[], main=strip("Main", effects=[gate]))

        def held_source(daw, name, instrument, root, notes, tempo, rate, seconds, plugin):
            return np.full((2, int(np.ceil(seconds * rate))), .5, dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            tail = Path(directory) / "tail.wav"
            frames = Path(directory) / "frames.wav"
            with patch("ableton2dawdreamer.runtime.sfizz.render_performance", held_source):
                for rate in (44100, 48000):
                    with self.subTest(rate=rate):
                        render(song, tail, rate, tail=0)
                        render(song, frames, rate, frames=round(rate * .2))
                        actual, expected = sf.read(tail)[0], sf.read(frames)[0]
                        self.assertGreater(np.max(np.abs(expected)), .4)
                        np.testing.assert_array_equal(actual, expected)

    def test_midi_stream_preserves_tied_note_on_order_and_release_velocity(self):
        data = midi_schedule([(63, 101, 0, 1, 27), (61, 88, 0, 1, 31),
                              (63, 70, 1, 0.5, 32)], 120, 48000, 128)
        self.assertIn(b"\x90\x3f\x65\0\x90\x3d\x58", data)
        self.assertIn(b"\x80\x3f\x1b\0\x80\x3d\x1f\0\x90\x3f\x46", data)
        with self.assertRaisesRegex(ValueError, "overlapping same-pitch"):
            midi_schedule([(61, 90, 0, 2, 27), (61, 88, 1, 2, 31)], 120, 48000, 128)
        with self.assertRaisesRegex(ValueError, "has no duration"):
            midi_schedule([(61, 90, 0, 1e-6, 27)], 120, 48000, 128)


def _read_juce_component(raw):
    size = int.from_bytes(raw[4:8], "little")
    encoded = ET.fromstring(raw[8:8 + size]).findtext("IComponent")
    count, _, payload = encoded.partition(".")
    alphabet = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
    bits = sum(alphabet.index(character) << (6 * index) for index, character in enumerate(payload))
    return bits.to_bytes(int(count), "little")


@unittest.skipUnless(os.environ.get("A2DD_SFIZZ_PLUGIN"), "set A2DD_SFIZZ_PLUGIN to the sfizz 1.2.3 VST3 bundle")
class SfizzNativeTests(unittest.TestCase):
    def test_native_restore_tuning_saved_cc_and_ordered_note_releases(self):
        import dawdreamer as daw
        from ableton2dawdreamer.runtime.sfizz import make_instrument

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sfz = root / "test.sfz"
            sfz.write_text("<region> sample=*sine key=70 locc20=70 ampeg_release=0.005\n"
                           "<region> sample=*square key=71 trigger=release_key lovel=80\n")
            scala = root / "test.scl"
            scala.write_text("One degree\n1\n2/1\n")
            patch = {"sfz": sfz.name, "tuning_file": scala.name,
                     "state": {"format": STATE_FORMAT, "version": 5,
                               "data": base64.b64encode(component()).decode()}}
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    engine = daw.RenderEngine(rate, 128)
                    engine.set_bpm(120)
                    # sfizz 1.2.3 substitutes attack velocity at release even
                    # though the SMF and VST3 event carry the saved off velocity.
                    notes = [(70, 93, 0.15, 0.2, 20), (71, 60, 0.4, 0.08, 100), (71, 115, 0.65, 0.07, 20)]
                    proc = make_instrument(engine, "native", patch, root, notes, 120, rate, 128,
                                           os.environ["A2DD_SFIZZ_PLUGIN"])
                    # JUCE's preset API restores the component but leaves its exposed
                    # parameter cache at defaults. Read back the actual native state.
                    saved = root / "restored.bin"
                    proc.save_state(str(saved))
                    actual = _read_juce_component(saved.read_bytes())
                    expected = component(str(sfz.resolve()), str(scala.resolve()))
                    self.assertEqual(actual[:len(expected) - 10], expected[:-10])
                    controllers = dict(struct.iter_unpack("<Hf", actual[len(expected) - 6:]))
                    self.assertEqual(controllers[20], 0.75)
                    self.assertTrue(engine.load_graph([(proc, [])]))
                    self.assertTrue(engine.render(0.45))
                    audio = engine.get_audio()[0]
                    self.assertEqual(audio.shape, (int(0.45 * rate),))
                    onset = int(rate * 0.075)
                    self.assertLess(np.max(np.abs(audio[:onset])), 1e-8)
                    self.assertGreater(np.max(np.abs(audio[onset:onset + 256])), 0.04)
                    steady = audio[onset + 256:round(rate * 0.16)]
                    up = np.flatnonzero((steady[:-1] < 0) & (steady[1:] >= 0))
                    self.assertAlmostEqual(rate / np.mean(np.diff(up)), 890, delta=3)
                    self.assertLess(np.max(np.abs(audio[round(rate * 0.245):round(rate * 0.352)])), 1e-6)
                    self.assertGreater(np.max(np.abs(audio[round(rate * 0.361):])), 0.01)

    def test_native_sustain_pitch_bend_and_controller_gating(self):
        for lane, opcode in (("cc1", "locc1"), ("cc4", "locc4"), ("channel_pressure", "lochanaft")):
            with self.subTest(lane=lane):
                self._check_native_gate(lane, opcode)

    def _check_native_gate(self, lane, opcode):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sfz = root / "perf.sfz"
            sfz.write_text(f"<region> sample=*sine key=69 {opcode}=64 bend_up=1200 ampeg_release=0.005\n")
            scala = root / "equal.scl"
            scala.write_text("Equal temperament\n12\n" + "\n".join(f"{i * 100}.0" for i in range(1, 13)) + "\n")
            project, song = _converted_set(root, component(str(sfz), str(scala), frequency=440))
            track, = song["tracks"]
            track["midi"] = []
            track["notes"] = [[69, 95, 0.08, 0.14, 42], [69, 110, 0.61, 0.09, 60]]
            track["midi_controllers"] = {
                "cc64": [[0.02, 1], [0.49, 1], [0.49, 0]],
                lane: [[0.08, 1], [0.55, 1], [0.55, 0]],
                "pitch_bend": [[0.02, 0], [0.28, 0], [0.28, 0.5]],
            }
            output = root / "performance.wav"
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    render(song, output, rate, tail=0.1, root=project, sfizz_plugin=os.environ["A2DD_SFIZZ_PLUGIN"])
                    audio = sf.read(output)[0][:, 0]

                    def segment(start, stop):
                        return audio[round(start * rate):round(stop * rate)]

                    def frequency(samples):
                        up = np.flatnonzero((samples[:-1] < 0) & (samples[1:] >= 0))
                        return rate / np.mean(np.diff(up))

                    self.assertLess(np.max(np.abs(segment(0, 0.039))), 1e-7)
                    self.assertAlmostEqual(frequency(segment(0.052, 0.128)), 440, delta=3)
                    # The note ended at 0.11 s, but sustain holds through the pitch-bend step.
                    self.assertAlmostEqual(frequency(segment(0.16, 0.24)), 440 * 2**0.5, delta=3)
                    sounding = np.max(np.abs(segment(0.16, 0.24)))
                    self.assertGreater(sounding, 0.02)
                    self.assertLess(np.max(np.abs(segment(0.28, 0.38))), sounding * 1e-3)

    def test_native_sampled_attacks_use_live_block_size(self):
        import dawdreamer as daw
        from ableton2dawdreamer.runtime.sfizz import make_instrument
        from tests.test_mix_stems import strip

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(12)
            sfz, sample = _sample_map(root, rng.uniform(-0.5, 0.5, 2400),
                                      " key=60 loop_mode=one_shot tune=17")
            instrument = {"kind": "sfizz", "sfz": str(sfz),
                          "sfz_dependencies": {"../samples/tone.wav": str(sample)},
                          "state": {"format": STATE_FORMAT, "version": 5,
                                    "data": base64.b64encode(component()).decode()}}
            notes = [(60, 100, 0, .02, 64), (60, 100, .035, .02, 64)]
            song = dict(tempo=120, end=.1, returns=[], main=strip("Main"),
                        tracks=[dict(strip("drums"), instrument=instrument, midi=[], notes=notes)])
            output = root / "mix.wav"
            plugin = os.environ["A2DD_SFIZZ_PLUGIN"]
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    frames = rate // 10
                    engine = daw.RenderEngine(rate, 512)
                    engine.set_bpm(120)
                    source = make_instrument(engine, "reference", instrument, root, notes, 120, rate, 512, plugin)
                    self.assertTrue(engine.load_graph([(source, [])]))
                    self.assertTrue(engine.render((frames + 1) / rate))
                    expected = engine.get_audio().T[:frames]
                    self.assertGreater(np.max(np.abs(expected)), .01)
                    render(song, output, rate, frames=frames, root=root, sfizz_plugin=plugin)
                    np.testing.assert_allclose(sf.read(output, dtype="float32")[0], expected,
                                               atol=5e-8, rtol=0)

    def test_native_converted_set_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(24000) / 48000)
            sfz, sample = _sample_map(root, tone, " key=81 ampeg_release=0.01")
            project, song = _converted_set(root, component(str(sfz)))
            sfz.unlink()
            sample.unlink()
            output = root / "mix.wav"
            with self.assertRaisesRegex(ValueError, "explicit render tail"):
                render(song, output, 48000, root=project)
            render(song, output, 48000, tail=0.1, root=project, sfizz_plugin=os.environ["A2DD_SFIZZ_PLUGIN"])
            output_audio, rate = sf.read(output)
            self.assertEqual(rate, 48000)
            self.assertEqual(output_audio.shape[1], 2)
            self.assertTrue(np.isfinite(output_audio).all())
            self.assertGreater(np.max(np.abs(output_audio)), 0.01)
