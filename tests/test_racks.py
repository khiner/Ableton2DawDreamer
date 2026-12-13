"""Nested Instrument Rack → Pitch/Analog/Utility and two choked Drum Rack pads."""
import math
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import ConversionError, convert, parse
from ableton2dawdreamer.portable import encode_assets, resolve_assets
from ableton2dawdreamer.runtime.instruments import mono_control_buffer
from ableton2dawdreamer.runtime.racks import branches, selector_gain
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
from tests.live_set_xml import read, set_value
from tests.test_conversion import write_live_set
from tests.test_render import render_cli

SET = FIXTURES / "devices/Nested Racks.als"


def isolated_analog(**settings):
    tree = read(SET)
    analog = tree.find(".//UltraAnalog")
    tree.find(".//Devices/InstrumentGroupDevice/..")[:] = [analog]
    set_value(analog, "SignalChain2/OscillatorToggle", False)
    for field, value in {"Envelope.1/AmpMod": 0, "Envelope.1/SustainLevel": 1,
                         "Envelope.1/ReleaseTime": .1, **settings}.items():
        set_value(analog, "SignalChain1/"+field, value)
    return tree


def render_analog(tree, note, seconds):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "analog.als"
        write_live_set(tree, path)
        song = parse(path)
        song["tracks"][0]["notes"] = [note]
        output = path.with_suffix(".wav")
        for rate in (44100, 48000):
            render(song, output, rate, frames=seconds*rate)
            yield rate, sf.read(output)[0]


class Racks(unittest.TestCase):
    def test_moved_set_and_shared_sample(self):
        song = parse(SET)
        portable, assets = encode_assets(song, FIXTURES.parents[1])
        self.assertEqual(len(assets["files"]), 1)
        self.assertEqual(resolve_assets(portable, assets, FIXTURES.parents[1]), song)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            convert(SET, root / "project")
            project = root / "moved set"
            shutil.move(root / "project", project)
            self.assertEqual(len(list((project / "samples").iterdir())), 1)
            # RMS from the same patch in Live 12.4.17, including the 1 ms pad choke.
            for rate, synth, pads in [(44100, .04475, [.00342, .04283]), (48000, .04477, [.00310, .03956])]:
                render_cli(project, root / "mix.wav", rate, "--tail", "0")
                audio, sr = sf.read(root / "mix.wav")
                self.assertEqual((sr, audio.shape), (rate, (rate*4, 2)))
                self.assertTrue(np.isfinite(audio).all())
                tone = audio[:int(1.5*rate), 0]
                self.assertEqual(np.argmax(abs(np.fft.rfft(tone))), 660)  # A4 after Pitch +12
                self.assertLess(abs(20*math.log10(np.mean(tone**2)**.5 / synth)), .5)
                hit = audio[round(2.0625*rate):round(2.25*rate)]
                np.testing.assert_allclose(np.mean(hit**2, axis=0)**.5, pads, atol=.00003)
                self.assertLess(abs(hit[60:, 0]).max(), 1e-6)
                self.assertGreater(abs(audio[3*rate:, 0]).max(), .1)

    def test_zones_precede_midi_effects_and_selector_controls_audio(self):
        rack = parse(SET)["tracks"][0]["instrument"]
        chain, pads = rack["chains"]
        chain.update(keys=[50, 70, 90, 110], velocities=[40, 60, 100, 120], selector=[0, 20, 60, 80])
        rack["selector"] = 5
        routed = list(branches(rack, [(50, 80, 0, .25), (70, 39, 1, .25), (75, 120, 2, .25)], 120, 3, None))
        self.assertEqual(len(routed), 1)
        self.assertEqual(routed[0][1], [(62, 4, 0, .25), (87, 6, 2, .25)])
        self.assertAlmostEqual(selector_gain(rack, chain), math.sin(math.pi*3/21))
        drum = pads["instrument"]
        first, second = branches(drum, [(36, 90, 0, 1), (37, 99, .25, .5)], 120, 1, None)
        self.assertEqual(first[1:], ([(60, 90, 0, .25)], [.25]))
        self.assertEqual(second[1], [(67, 99, .25, .5)])

    def test_analog_mono_priority(self):
        notes = [(55, 100, .25, 2), (64, 94, .6, 2.1), (50, 80, 1.5, .4)]
        for priority, keys in enumerate(((64, 64), (55, 50), (64, 50))):
            settings = dict(priority=priority, glide=0, legato=True)
            lanes = mono_control_buffer(notes, 120, 48000, settings, 0)
            np.testing.assert_allclose(69+12*np.log2(lanes[0, [24000, 38400]]/440), keys, atol=.001)

    def test_nested_operator_keeps_clip_bend(self):
        source = FIXTURES / "instrument_probes/Operator Pitch Bend.als"
        tree = read(source)
        devices = tree.find(".//MidiTrack/DeviceChain/DeviceChain/Devices")
        for _ in range(2):
            rack = read(SET).find(".//InstrumentGroupDevice")
            rack.find("Branches")[:] = [rack.find("Branches/InstrumentBranch")]
            rack.find(".//MidiToAudioDeviceChain/Devices")[:] = [devices[0]]
            devices[0] = rack
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested.als"
            write_live_set(tree, path)
            nested = parse(path)
            for rate in (44100, 48000):
                output = path.with_suffix(".wav")
                render(nested, output, rate, tail=0)
                reference = sf.read(FIXTURES / "audio" / str(rate) / "Operator Pitch Bend.aif")[0]
                audio = sf.read(output)[0]
                self.assertLess(np.linalg.norm(audio-reference)/np.linalg.norm(reference), .002)

    def test_analog_retrigger_phase_and_tremolo(self):
        tree = isolated_analog(OscillatorWaveShape=0, FilterToggle=False, LFOToggle=True,
                               LFOGateReset=True, LFOSpeed=.5, AmplifierLFOAmpMod=1)
        # Complex A4 amplitude measured in Live 12.4.17, 125 ms into the note.
        expected = {44100: .02951-.04935j, 48000: -.01372-.05859j}
        for rate, stereo in render_analog(tree, (69, 100, 12.25, 3), seconds=8):
            audio = stereo[:, 0]
            start = round(6.25*rate)
            carrier = 2*np.fft.rfft(audio[start:start+rate])[440]/rate
            self.assertLess(abs(carrier-expected[rate]), .001)
            self.assertAlmostEqual(abs(audio).max(), .12695, delta=.002)

    def test_analog_steep_bandpass(self):
        tree = isolated_analog(FilterType=3, FilterQFactor=.6, FilterCutoffFrequency=.5,
                               FilterEnvCutoffMod=0, FilterDrive=0)
        for rate, audio in render_analog(tree, (36, 100, .25, 1.25), seconds=2):
            self.assertAlmostEqual(10*math.log10(np.mean(audio**2)), -25.28, delta=.3)

    def test_analog_dual_path_sync_and_release(self):
        tree = read(SET)
        patch = tree.find(".//UltraAnalog")
        for field, value in {"AmplifierToggle": True, "FilterToggle": True, "FilterType": 6,
                             "FilterCutoffFrequency": .22, "FilterEnvCutoffMod": 0,
                             "OscillatorBalance": 0, "OscillatorWaveShape": 2, "LFOToggle": True,
                             "LFOSyncToggle": 1, "LFOSync": 13, "AmplifierLFOPanMod": .5}.items():
            set_value(patch, "SignalChain2/"+field, value)
        tree.find(".//InstrumentGroupDevice/Branches").remove(tree.findall(".//InstrumentBranch")[1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two.als"
            write_live_set(tree, path)
            song = parse(path)
            track = song["tracks"][0]
            control = track["instrument"]["chains"][0]["instrument"]["controls"]
            self.assertEqual(control["lfoHz2"], 2)
            track["notes"] = [(57, 90, 0, 1), (64, 95, .25, .75)]
            song["end"] = 1
            render(song, path.with_suffix(".wav"), 48000)
            audio, _ = sf.read(path.with_suffix(".wav"))
            self.assertGreater(np.std(audio[:, 0]-audio[:, 1]), .001)
            self.assertGreater(abs(audio[27000:30000]).max(), .001)
            self.assertLess(abs(audio[-10:]).max(), .001)
            set_value(patch, "SignalChain2/FilterType", 10)
            write_live_set(tree, path)
            with self.assertRaisesRegex(ConversionError, "Synth.*FilterType"):
                parse(path)
