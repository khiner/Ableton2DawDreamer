"""Exercise Sampler using the saved sample-map fields shared with Simpler."""
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import parse
from ableton2dawdreamer.runtime.sampler import render
from tests.live_set_xml import FIXTURES, read, save, set_value
from tests.test_render import convert_cli, render_cli


class SamplerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source" / "Sampler.als"
        self.source.parent.mkdir()
        self.tree = read(FIXTURES / "devices/Simpler.als")
        self.device = self.tree.find(".//OriginalSimpler")
        self.device.tag = "MultiSampler"
        for key, value in {"Globals/IsSimpler": False, "VolumeAndPan/Volume": 0,
                           "VolumeAndPan/VolumeVelScale": 0, "Pitch/Envelope/IsOn": False}.items():
            set_value(self.device, key, value)
        self.parts = self.device.find("Player/MultiSampleMap/SampleParts")
        self.part = self.parts[0]
        set_value(self.part, "RootKey", 69)
        set_value(self.part, "SampleEnd", 47999)
        set_value(self.part, "SampleRef/FileRef/RelativePath", "tone.wav")
        sf.write(self.source.with_name("tone.wav"), .4*np.sin(np.arange(48000)*np.pi/80), 48000)

    def patch(self):
        save(self.tree, self.source)
        return parse(self.source)["tracks"][0]["instrument"]

    def test_zones_after_relocation(self):
        quiet = deepcopy(self.part)
        quiet.set("Id", "1")
        self.parts.append(quiet)
        for edge in ("Max", "CrossfadeMax"):
            set_value(quiet, "VelocityRange/"+edge, 80)
        for edge in ("Min", "CrossfadeMin"):
            set_value(self.part, "VelocityRange/"+edge, 81)
        set_value(quiet, "RootKey", 57)
        save(self.tree, self.source)
        convert_cli(self.source, self.root/"project")
        moved = (self.root/"project").rename(self.root/"Moved Sampler")
        shutil.rmtree(self.source.parent)
        self.assertEqual(len(list((moved/"samples").iterdir())), 1)
        for rate in (44100, 48000):
            out = self.root/"out.wav"
            render_cli(moved, out, rate, cwd=self.root)
            audio, _ = sf.read(out)
            for beat, hz in ((1, 300), (3, 600)):
                start = int(rate*(beat*.5+.025))
                spectrum = abs(np.fft.rfft(audio[start:start+rate//5, 0], n=rate))
                self.assertAlmostEqual(spectrum.argmax(), hz, delta=1)

    def test_round_robin_modes_and_selector(self):
        for i in (1, 2):
            part = deepcopy(self.part)
            part.set("Id", str(i))
            set_value(part, "RootKey", 69-12*i)
            self.parts.append(part)
        set_value(self.device, "Player/MultiSampleMap/RoundRobin", True)
        notes = [(69, 100, i*.1, .025, 64) for i in range(24)]
        for mode in range(4):
            set_value(self.device, "Player/MultiSampleMap/RoundRobinMode", mode)
            patch = self.patch()
            pcm = render(patch, self.root, notes, 1, 48000, 2.4)[0]
            bins = [abs(np.fft.rfft(pcm[i:i+960])).argmax() for i in range(0, len(pcm), 4800)]
            self.assertEqual(set(bins), {6, 12, 24})
            if mode < 2:
                self.assertEqual(bins, ([6, 12, 24] if mode == 0 else [24, 12, 6])*8)
            elif mode == 2:
                self.assertTrue(all(a != b for a, b in zip(bins, bins[1:])))
        for i, part in enumerate(self.parts):
            for edge in ("Min", "Max", "CrossfadeMin", "CrossfadeMax"):
                set_value(part, "SelectorRange/"+edge, i)
        patch = self.patch()
        patch["automation"] = {"selector": [[0, 2], [.1, 1], [.2, 0]]}
        pcm = render(patch, self.root, notes[:3], 1, 48000, None)[0]
        self.assertEqual([abs(np.fft.rfft(pcm[i:i+960])).argmax() for i in (0, 4800, 9600)], [24, 12, 6])

    def test_reentering_velocity_layer_restarts_round_robin(self):
        from ableton2dawdreamer.runtime.racks import instrument_notes

        patch = self.patch()
        patch.update(round_robin=0, reset_beats=0)
        layer = patch["sample_layers"][0]
        patch["sample_layers"] = [dict(layer, velocities=zone, root_key=root)
                                  for zone, root in (([1, 1, 62, 62], 69), ([1, 1, 62, 62], 57),
                                                     ([63, 63, 127, 127], 45))]
        notes = instrument_notes(patch, [(69, v, .1*i, .025, 64)
                                         for i, v in enumerate((62.9, 60, 60, 80, 60))])
        self.assertEqual(notes[0][1], 62.9)
        pcm = render(patch, self.root, notes, 1, 48000, .5)[0]
        self.assertEqual([abs(np.fft.rfft(pcm[i:i+960])).argmax() for i in range(0, 24000, 4800)],
                         [6, 12, 6, 24, 6])

    def test_exponential_release_frees_voice_before_linear_release(self):
        patch = self.patch()
        patch["voices"] = 1
        amp = patch["controls"]["amp"]
        amp.update(release=.5, attack=.001, mode=0, levels=[0, 1, 1, 0])
        # Live delays the new attack by 1 ms only if the first voice is still busy.
        for slope, gap, delay in ((1, .35, 48), (1, .4, 0), (0, .4, 48)):
            amp["releaseSlope"] = slope
            notes = [(69, 100, 0, .05, 64), (69, 100, .05+gap, .05, 64)]
            first = render(patch, self.root, notes[:1], 1, 48000, None)[0]
            both = render(patch, self.root, notes, 1, 48000, None)[0]
            start = round((.05+gap)*48000)
            np.testing.assert_allclose(both[start+48:start+240], first[48-delay:240-delay], atol=1e-6)

    def test_overlapping_note_expression(self):
        notes = self.tree.find(".//MidiClip/Notes")
        keys = notes.find("KeyTracks")
        second = deepcopy(keys[0])
        second.set("Id", "10")
        keys.append(second)
        set_value(second, "MidiKey", 57)
        keys[0].find("Notes").remove(keys[0].find("Notes")[1])
        second.find("Notes").remove(second.find("Notes")[0])
        second.find("Notes")[0].set("Time", "0")
        # Pressure opens the upper note's gain. Slide pans only the lower one.
        for slot, target, amount in [(0, 18, 50), (4, 19, 100)]:
            set_value(self.device, f"MidiCtrl.{slot}/ModConnections.0/Connection", target)
            set_value(self.device, f"MidiCtrl.{slot}/ModConnections.0/Amount", amount)
        events = notes.find("PerNoteEventStore/EventLists")
        for note, cc, value in [(1, -2, 2048), (1, -1, 127), (2, 74, 127)]:
            lane = ET.SubElement(events, "PerNoteEventList", Id=str(len(events)), NoteId=str(note), CC=str(cc))
            ET.SubElement(ET.SubElement(lane, "Events"), "PerNoteEvent", TimeOffset="0", Value=str(value))
        save(self.tree, self.source)
        convert_cli(self.source, self.root/"project")
        for rate in (44100, 48000):
            out = self.root/"out.wav"
            render_cli(self.root/"project", out, rate)
            signal = sf.read(out)[0][int(rate*.54):int(rate*.74)]
            peaks = abs(np.fft.rfft(signal, n=rate, axis=0)).argmax(axis=0)
            np.testing.assert_array_equal(peaks, [600, 150])
            self.assertAlmostEqual(np.linalg.norm(signal[:, 0])/np.linalg.norm(signal[:, 1]), 2, delta=.01)

    def test_driven_low_pass_circuits(self):
        patch = self.patch()
        c = patch["controls"]
        c.update(filter=0, cutoff=385, resonance=.35, steep=False, morph=0,
                 drive=12, filter_key=0, filter_vel=0, lfo_filter=0)
        # Live 12.4.17, sustained 300 Hz sine at 0.4 peak, +12 dB input drive.
        for rate in (44100, 48000):
            for circuit, rms in enumerate((.919, .835, .757, .625), 1):
                c["circuit"] = circuit
                pcm = render(patch, self.root, [(69, 98, 0, .46, 64)], 1, rate, .4)
                steady = pcm[:, round(.1275*rate):round(.3275*rate)]
                self.assertLess(abs(20*np.log10(np.sqrt(np.mean(steady**2))/rms)), 1.1)

    def test_ping_pong_and_release(self):
        for key, value in {"SampleEnd": 23999, "SustainLoop/Start": 6000, "SustainLoop/End": 12000,
                           "SustainLoop/Mode": 2, "ReleaseLoop/Mode": 0}.items():
            set_value(self.part, key, value)
        set_value(self.device, "VolumeAndPan/Envelope/ReleaseTime", 700)
        set_value(self.device, "VolumeAndPan/Envelope/ReleaseSlope", 0)
        for rate in (44100, 48000):
            patch = self.patch()
            notes = [(69, 100, 0, .3, 100)]
            pcm = render(patch, self.root, notes, 1, rate, None)
            # The reverse leg continues after note-off. It turns at frame 6000,
            # then the read head runs forward to the sample end at about .75s.
            self.assertGreater(abs(pcm[:, int(rate*.7):int(rate*.73)]).max(), .1)
            self.assertLess(abs(pcm[:, int(rate*.76):]).max(), 1e-7)
            np.testing.assert_array_equal(render(patch, self.root, notes, 1, rate, .4), pcm[:, :int(rate*.4)])

    def test_release_finishes_loop_crossfade(self):
        sf.write(self.source.with_name("tone.wav"), np.arange(48000)/48000, 48000, subtype="FLOAT")
        for field, value in {"SustainLoop/Start": 6000, "SustainLoop/End": 11999,
                             "SustainLoop/Mode": 1, "SustainLoop/Crossfade": 1200,
                             "ReleaseLoop/Mode": 0}.items():
            set_value(self.part, field, value)
        set_value(self.device, "VolumeAndPan/Envelope/ReleaseTime", 500)
        set_value(self.device, "VolumeAndPan/Envelope/ReleaseSlope", 0)
        patch = self.patch()
        for rate in (44100, 48000):
            pcm = render(patch, self.root, [(69, 100, 0, .24, 64)], 1, rate, None)
            # At .26 s the new head has read 10 ms past the 125 ms loop start.
            self.assertAlmostEqual(pcm[0, round(rate*.26)], .135*.96, delta=.0001)

    def test_fm_and_am_read_the_same_sine_at_different_rates(self):
        patch = self.patch()
        # A fixed oscillator moves the read head by 1024 source frames at
        # full depth in FM. The same depth controls amplitude in AM.
        osc = dict(fixed=True, hz=100, wave=0, level=.1, sensitivity=0,
                   envelope=patch["controls"]["amp"])
        patch["controls"]["osc"] = osc
        for rate in (44100, 48000):
            start, end = rate//10, rate//5
            t = np.arange(start, end)/rate
            mod = np.sin(2*np.pi*100*(t+1/rate))
            for am in (False, True):
                osc["am"] = am
                pcm = render(patch, self.root, [(69, 100, 0, .3, 100)], 1, rate, None)
                if am:
                    expected = .4*np.sin(2*np.pi*300*t)*(1-.1*(1+mod))
                else:
                    expected = .4*np.sin(2*np.pi*300*(t+102.4*mod/48000))
                np.testing.assert_allclose(pcm[0, start:end], expected, atol=.0001)

    def test_pedal_pitch_and_voice_stealing(self):
        for field, value in {"Globals/NumVoices": 0, "MidiCtrl.3/ModConnections.0/Connection": 7,
                             "MidiCtrl.3/ModConnections.0/Amount": 50}.items():
            set_value(self.device, field, value)
        patch = self.patch()
        patch["midi_controllers"] = {"cc4": [[0, 0], [.1, 0], [.1, 1]]}
        for rate in (44100, 48000):
            notes = [(69, 110, 0, .55, 64), (57, 100, .3, .18, 64)]
            pcm = render(patch, self.root, notes, 1, rate, None)
            for i, hz in ((0, 300), (1, 600), (3, 300)):
                start = i*rate//10 + 200
                self.assertEqual(abs(np.fft.rfft(pcm[0, start:start+rate//20])).argmax(), hz//20)
