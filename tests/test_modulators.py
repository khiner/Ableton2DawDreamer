"""Recover the mapped Utility balance from stereo output, as in the Live 12 probes."""

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import ConversionError, parse
from ableton2dawdreamer.runtime import macros, modulators
from tests import FIXTURES
from tests.live_set_xml import clip_envelope, envelope, field, rack, read, save, set_value, signal_set
from tests.test_conversion import example_midi
from tests.test_device_routing import moved_project
from tests.test_racks import bind
from tests.test_render import render_cli


def modulator(name, slot, controls, *, state=None, mod=False):
    midi = name.endswith(" MIDI") or name == "Expression Control"
    dev = ET.Element("MxDeviceMidiEffect" if midi else "MxDeviceAudioEffect", Id="799")
    path = "MIDI" if midi else "Audio"
    directory = name + ("/Expression Control" if name == "Expression Control" else "")
    patch = f"Devices/{path} Effects/{directory}/Ableton Folder Info/{name}.amxd"
    for key, setting in dict(Type=2, RelativePathType=7, RelativePath=patch).items():
        field(dev, "PatchSlot/Value/MxPatchRef/FileRef/"+key, setting)
    fields = ET.SubElement(ET.SubElement(dev, "ParameterList"), "ParameterList")
    for key, setting in controls.items():
        param = ET.SubElement(fields, "MxDFloatParameter")
        field(param, "Name", key)
        field(param, "Remoteable" if key.startswith(("Target", "Modulation")) else "Timeable/Manual", setting)
    if state:
        field(dev, "BlobSlot/Value/MxDBlob/Blob", "").text = (json.dumps(state).encode()+b"\0").hex()
    refs = ET.SubElement(ET.SubElement(dev, "IdRefList"), "IdRefList")
    for suffix, prop in [("16::obj-5", "id"), ("10" if mod else "5", "")]:
        ref = ET.SubElement(refs, "MxDIdRef")
        field(ref, "Name", f"obj-{slot}.1::obj-{suffix}")
        field(ref, "LomId", 903)
        field(ref, "Property", prop)
    return dev


OSC = {"Depth": 100, "Offset": 0, "Sync Rate": 9, "Time Mode": 1, "Jitter": 0, "Smooth": 0}
LFO = {**OSC, "Sync Rate": 15, "Phase": 0, "Steps": 0, "Hold": 0, "Shape": 0, "WaveShape": 0,
       "Modulation Amount 1": 25}
FOLLOWER = {"Gain": -19.9712677, "Rise": 0, "Fall": 0, "Delay": 0, "Delay Mode": 0}
SHAPER = {"textedit": ["0. 0. 0. 0. 0.985099 0. 1000. 0. -0.5"]}


class Modulators(unittest.TestCase):
    def project(self, tree, audio=None, **samples):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root/"source").mkdir()
        if audio is not None:
            samples["Signal"] = audio
        for name, data in samples.items():
            sf.write(root/f"source/{name}.wav", data, 48000, subtype="FLOAT")
        return moved_project(root, tree)

    def check_pan(self, project, times, expected):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                output = project.parent/"mix.wav"
                render_cli(project, output, rate, "--tail", "0", cwd=project.parent)
                audio = sf.read(output)[0]
                left, right = np.abs(audio[np.round(np.array(times)*rate).astype(int)]).T
                np.testing.assert_allclose(np.arctan2(right, left)*2/np.pi, expected, atol=.005)

    def test_clip_controls_follow_automation_and_restore_base_between_clips(self):
        tree, clip = example_midi()
        track = tree.find(".//MidiTrack")
        mixer = track.find("DeviceChain/Mixer")
        utility = track.find(".//Devices/StereoGain")
        set_value(utility, "Gain", 1)
        set_value(mixer, "Pan", -.25)
        # The base transpose steps while a two-beat envelope repeats independently.
        op = track.find(".//Devices/Operator")
        op.find("Globals/Transpose").remove(op.find("Globals/Transpose/AutomationTarget"))
        envelope(track, op, "Globals/Transpose", 999901, "FloatEvent", [(0, 0), (3, 0), (3, 3)])
        pitch = op.find("Globals/Transpose/ModulationTarget").get("Id")
        clip_envelope(clip, pitch, [(0, 12), (1, 12), (1, -3)], loop=(0, 2, 0))
        for node, path, amount in ((mixer, "Volume", 0), (mixer, "Pan", 1),
                                   (mixer, "Sends/TrackSendHolder/Send", 0), (utility, "Gain", 0)):
            clip_envelope(clip, node.find(path+"/ModulationTarget").get("Id"), [(0, amount)])
        project, song = self.project(tree)
        for rate in (44100, 48000):
            t = modulators.prepare(song, rate, rate*3, None)["tracks"][0]
            def values(points):
                return np.interp([.5, 1.5, 2.5, 3.5, 4.5, 5.5], *np.array(points).T)
            np.testing.assert_allclose(values(t["instrument"]["automation"]["opTranspose"]),
                                       [0, 12, -3, 15, 0, 3], atol=1e-8)
            np.testing.assert_allclose(values(t["automation"]["pan"]), [-.25, .5, .5, .5, .5, -.25])
            # Live 12.4.17 measured travel at half depth, relative to each saved gain.
            for points, base, drop in ((t["automation"]["level"], 1, 17),
                                       (next(iter(t["send_automation"].values())), .5, 17),
                                       (t["effects"][0]["automation"]["level"], 1, 17.5)):
                np.testing.assert_allclose(20*np.log10(values(points)/base), [0, *([-drop]*4), 0], atol=.03)
            render_cli(project, project.parent/"mix.wav", rate, "--tail", "0", cwd=project.parent)

    def test_warp_switch_activates_device_modulation(self):
        for warped in (False, True):
            tree = signal_set(4, IsWarped=warped, **{"Loop/LoopEnd": 4 if warped else 2.5})
            clip = tree.find(".//AudioTrack//ArrangerAutomation/Events/AudioClip")
            for i, m in enumerate(clip.find("WarpMarkers")):
                m.attrib.update(BeatTime=str(i*4), SecTime=str(i*2.5))
            utility = read(FIXTURES/"devices/Operator.als").find(".//StereoGain")
            tree.find(".//AudioTrack/DeviceChain/DeviceChain/Devices").append(utility)
            set_value(utility, "Balance", .4)
            clip_envelope(clip, utility.find("Balance/ModulationTarget").get("Id"),
                          [(0, -.5), (1, -.5), (1, 1)], loop=(0, 2, 0))
            project, _ = self.project(tree, np.full((120000, 2), .125))
            self.check_pan(project, [.3, .9, 1.5, 2.1], [.55, 1, .55, 1] if warped else [.7]*4)

    def test_audio_sources(self):
        clips = signal_set(4, **{"Loop/LoopEnd": 2.5, "Loop/OutMarker": 2.5})
        devices = clips.find(".//AudioTrack/DeviceChain/DeviceChain/Devices")
        utility = read(FIXTURES/"devices/Operator.als").find(".//StereoGain")
        set_value(utility, "Balance/LomId", 903)
        set_value(utility, "Gain", 1)
        steps = np.repeat([.125, .25, .5, .0625, .01], 24000)
        shaper = modulator("Shaper", 28, dict(OSC, Phase=0, Shape=0), state=SHAPER)
        follower = modulator("Envelope Follower", 1, FOLLOWER)
        for source, expected in [(modulator("LFO", 7, LFO, mod=True), [.73524, .64058, .49222, .27059, .33462]),
                                 (shaper, [.58775, .18064, .94381, .10810, .23812]),
                                 (follower, [.17678, .17678, .35355, .70711, .08839])]:
            with self.subTest(expected=expected):
                devices[:] = [source, utility]
                project, _ = self.project(clips, np.column_stack([steps, steps]))
                self.check_pan(project, [.15, .4, .65, 1.1, 1.6], expected)

        # Put the detector after its target. The panned signal drives the next pass.
        devices[:] = [utility, follower]
        project, _ = self.project(clips, np.full((120000, 2), .125))
        self.check_pan(project, [.15, .65, 1.6], [.15085]*3)

        # The second Shaper slot controls gain during the same balance reset.
        controls = {"TargetMin[14]": 31, "TargetMax[12]": 81, "TargetMin[4]": 32, "TargetMax[6]": 82}
        shaper = modulator("Shaper", 28, dict(OSC, Phase=0, Shape=0, **controls), state=SHAPER)
        ref = ET.SubElement(shaper.find("IdRefList/IdRefList"), "MxDIdRef")
        field(ref, "Name", "obj-62::obj-1.1::obj-16::obj-5")
        field(ref, "LomId", 904)
        set_value(utility, "Gain/LomId", 904)
        devices[:] = [shaper, utility]
        project, _ = self.project(clips, np.full((120000, 2), .125))
        output = project.parent/"sweep.wav"
        render_cli(project, output, 48000, "--tail", "0", cwd=project.parent)
        np.testing.assert_allclose(sf.read(output)[0][60600:60625:12],
                                   [[.33559, .91980], [.48506, 1.37000], [.63453, 1.82020]], atol=.001)

    def test_external_follower(self):
        tree = signal_set(4, **{"Loop/LoopEnd": 2.5})
        tracks = tree.find("LiveSet/Tracks")
        devices = tracks[0].find("DeviceChain/DeviceChain/Devices")
        utility = read(FIXTURES/"devices/Operator.als").find(".//StereoGain")
        set_value(utility, "Balance/LomId", 903)
        set_value(utility, "Gain", 1)
        key = signal_set(4, **{"Loop/LoopEnd": 2.5, "SampleRef/FileRef/RelativePath": "Key.wav"}).find(".//AudioTrack")
        key.set("Id", "101")
        tracks.append(key)
        set_value(key, "DeviceChain/AudioOutputRouting/Target", "AudioOut/None")
        set_value(key, "DeviceChain/Mixer/Volume", .5)
        key.find("DeviceChain/DeviceChain/Devices").append(read(FIXTURES/"devices/Operator.als").find(".//StereoGain"))
        steps = np.repeat([.125, .25, .5, .0625, .01], 24000)
        for tap, mix, expected in [
            ("PreFxOut", 100, [.17678, .35355, .70711, .08839, .01414]),
            ("PostFxOut", 50, [.1875, .25, .375, .15625, .13]),
            ("TrackOut", 25, [.18023, .19715, .23097, .17178, .16467]),
        ]:
            with self.subTest(tap=tap):
                set_value(key, "DeviceChain/Mixer/Speaker", tap == "TrackOut")
                source = modulator("Envelope Follower", 1, dict(FOLLOWER, Sidechain=1, Mix=mix))
                route = ET.SubElement(ET.SubElement(ET.SubElement(source, "Routables"), "InRoutings"),
                                      "MxDInRoutable", Id="1")
                field(route, "Routable/Target", f"AudioIn/Track.101/{tap}")
                devices[:] = [source, utility]
                project, _ = self.project(tree, np.full((120000, 2), .125), Key=np.column_stack([steps, steps]))
                self.check_pan(project, [.15, .65, 1.1, 1.6, 2.1], expected)

    def test_lfo_waveform_steps_and_smoothing(self):
        tree = signal_set(4, **{"Loop/LoopEnd": 2.5})
        devices = tree.find(".//AudioTrack/DeviceChain/DeviceChain/Devices")
        utility = read(FIXTURES/"devices/Operator.als").find(".//StereoGain")
        set_value(utility, "Balance/LomId", 903)
        set_value(utility, "Gain", 1)
        controls = {**LFO, "Sync Rate": 9}
        for settings, pan in [
            (dict(WaveShape=-70), [.966, 1., .045, .888, 1., .026, .988]),
            (dict(Smooth=50), [.149, .52, .837, .216, .607, .832, .165]),
            (dict(Shape=3, Steps=11, WaveShape=20), np.array([13, 4, 3, 13, 3, 3, 11])/14),
        ]:
            with self.subTest(settings=settings):
                devices[:] = [modulator("LFO", 7, controls | settings), utility]
                project, _ = self.project(tree, np.full((120000, 2), .125))
                self.check_pan(project, [1.02, 1.19, 1.37, 1.59, 1.84, 2., 2.31], pan)

        # Halfway through a full-width square wave transition both channels
        # measure half the hard-panned signal, within one frame at 44.1 kHz.
        devices[:] = [modulator("LFO", 7, dict(controls, Shape=4, WaveShape=40)), utility]
        project, _ = self.project(tree, np.full((120000, 2), .125))
        for rate in (44100, 48000):
            output = project.parent/"square.wav"
            render_cli(project, output, rate, "--tail", "0", cwd=project.parent)
            midpoint = round(1.25*rate) + 512 + rate//2000
            np.testing.assert_allclose(sf.read(output)[0][midpoint], .125/np.sqrt(2), atol=.0041)

    def test_random_shapes(self):
        phase = np.arange(1024*64)/64
        for shape, spread in [(5, .29), (6, .5), (7, .225), (8, .25)]:
            def draw():
                return modulators._lfo(dict(LFO, Shape=shape), phase, np.random.default_rng(42))

            values = draw()
            np.testing.assert_array_equal(values, draw())
            self.assertAlmostEqual(values.mean(), .5, delta=.03)
            self.assertAlmostEqual(values.std(), spread, delta=.02)
            if shape == 7:
                np.testing.assert_allclose(values[::32], .5)
            if shape == 8:
                weight = .5 - .5*np.cos(np.pi/4)
                np.testing.assert_allclose(values[16:-48:64], values[:-64:64]*(1-weight)+values[64::64]*weight)

    def test_midi_sources(self):
        tree = read(FIXTURES/"devices/Operator.als")
        devices = tree.find(".//MidiTrack/DeviceChain/DeviceChain/Devices")
        set_value(devices[-1], "Balance/LomId", 903)
        expression = {"Source 1": 0, "Range Min 1": 1, "Range Max 1": 100,
            "Curve Min 1": 0, "Curve Max 1": 127, "Curve Type 1": 0, "Curve A 1": 0, "Curve B 1": 0,
            "Mid X 1": 64, "Mid Y 1": 64, "Smoothing Rise 1": 0, "Smoothing Fall 1": 0, "Smoothing Type 1": 0}
        velocity = modulator("Expression Control", 25, expression)
        env = modulator("Envelope MIDI", 17, {"Amount": 100, "Attack": 2502.2876, "Decay": 7179.61621,
            "Release": 7179.61621, "Attack Slope": 0, "Decay Slope": 0, "Release Slope": 0, "Sustain": -30.018404,
            "Sustain Mode": 1, "Global Time": 2.08594775, "Velocity": 1, "Loop Mode": 0,
            "Env.Feedback": 0, "Env Echo Time": 0})
        shaper = modulator("Shaper MIDI", 28, dict(OSC, Loop=0, Rand=0, Velocity=0, Echoamount=0, Echotime=100),
                           state={"Shaper": [1000, 0, 1, 0, 0, 0, 0, 0, .985099, 0, 0, 1000, 0, 0, -.5, "curve"]})
        for source, expected in [(velocity, [.78953]*4+[.47772]), (env, [.74265, .69182, .64098, .59017, .41509]),
                                 (shaper, [.78556, .61706, .47853, .36468, .61706])]:
            with self.subTest(expected=expected):
                devices.insert(0, source)
                project, _ = self.project(tree)
                devices.remove(source)
                self.check_pan(project, [.55, .60, .65, .7, 1.6], expected)

        # Route CC11 through the fifth row, leaving both note velocities untouched.
        row = {key[:-1]+"5": val for key, val in expression.items()}
        row["Source 5"] = 5
        devices.insert(0, modulator("Expression Control", 61, row))
        track = tree.find(".//MidiTrack")
        target = track.find("DeviceChain/MainSequencer/MidiControllers/ControllerTargets.13")
        clip = track.find(".//ArrangerAutomation/Events/MidiClip")
        clip_envelope(clip, target.get("Id"), [(0, 0), (1, 127)])
        project, song = self.project(tree)
        self.assertIn("cc11", song["tracks"][0]["midi_controllers"])
        self.check_pan(project, [.55, .65, 1.6], [.109, .307, 1])

        # Two shorter keys retrigger while the first sustains through beat one.
        devices[0] = env
        clip.find("Envelopes/Envelopes").clear()
        keys = clip.find("Notes/KeyTracks")
        keys.clear()
        for i, (start, length, velocity) in enumerate([(0, 1, 115), (.175, .18, 37), (.42, .2, 88)]):
            key = ET.SubElement(keys, "KeyTrack", Id=str(i+1))
            field(key, "MidiKey", 60+2*i)
            ET.SubElement(ET.SubElement(key, "Notes"), "MidiNoteEvent", Time=str(start),
                          Duration=str(length), Velocity=str(velocity), NoteId=str(i+1))
        project, _ = self.project(tree)
        self.check_pan(project, [.68, .77, .85, .90, .97], [.2588, .64462, .57304, .52831, .46568])
        devices[0] = shaper
        project, _ = self.project(tree)
        self.check_pan(project, [.5875, .71, .713], [.6562, .5513, .9776])

    def test_remote_to_macro_and_missing_target(self):
        tree = signal_set(4, **{"Loop/LoopEnd": 2.5})
        devices = tree.find(".//AudioTrack/DeviceChain/DeviceChain/Devices")
        utility = read(FIXTURES/"devices/Utility.als").find(".//StereoGain")
        bind(utility, "Balance", 0, -1, 1)
        group = rack((1, [utility]))
        for key, setting in {"Manual": 0, "LomId": 903, "MidiControllerRange/Min": 0,
                             "MidiControllerRange/Max": 127}.items():
            field(group, "MacroControls.0/"+key, setting)
        devices[:] = [group, modulator("LFO", 7, {**LFO, "TargetMin[7]": 75, "TargetMax[7]": 25})]
        project, song = self.project(tree, np.full((120000, 2), .125))
        resolved = macros.prepare(modulators.prepare(song, 48000, 120000, None))
        lane = resolved["tracks"][0]["effects"][0]["chains"][0]["effects"][0]["automation"]["balance"]
        np.testing.assert_allclose([lane[0][1], max(p[1] for p in lane)], [-.5, .5], atol=.0001)
        set_value(group, "MacroControls.0/LomId", 0)
        path = project.parent/"bad.als"
        sf.write(path.parent/"Signal.wav", np.zeros((120000, 2)), 48000)
        save(tree, path)
        with self.assertRaisesRegex(ConversionError, "target LomId 903"):
            parse(path)

    def test_cross_track_mod_adds_to_automation_from_an_empty_track(self):
        tree = signal_set(4, **{"Loop/LoopEnd": 2.5})
        tracks = tree.find("LiveSet/Tracks")
        control = signal_set(4).find(".//AudioTrack")
        control.set("Id", "101")
        control.find(".//ArrangerAutomation/Events").clear()
        control.find("DeviceChain/DeviceChain/Devices").append(modulator("LFO", 7, LFO, mod=True))
        tracks.append(control)
        utility = read(FIXTURES/"devices/Operator.als").find(".//StereoGain")
        set_value(utility, "Balance/LomId", 903)
        tracks[0].find("DeviceChain/DeviceChain/Devices").append(utility)
        utility.find("Balance").remove(utility.find("Balance/AutomationTarget"))
        envelope(tracks[0], utility, "Balance", 888888, "FloatEvent", [(-1, -.25), (0, -.25), (4, .25)])
        project, song = self.project(tree, np.full((120000, 2), .125))
        self.assertEqual(len(song["tracks"]), 2)
        self.check_pan(project, [.15, .4, .65, 1.1, 1.6],
                       [.73524-.11, .64058-.085, .49222-.06, .27059-.015, .33462+.035])
