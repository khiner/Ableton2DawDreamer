"""Exercise new audio effects on shared buses in a relocated project."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import shutil

import dawdreamer as daw
import numpy as np
import soundfile as sf

from ableton2dawdreamer.runtime.automation import automate, effect_automation_block
from ableton2dawdreamer.runtime.render import render
from tests.live_set_xml import envelope, insert, read, save, set_value
from tests.test_mix_stems import strip
from tests.test_render import ROOT, convert_cli, render_cli


def moved_project(folder, tree):
    source = folder / "source" / "probe.als"
    save(tree, source)
    project = folder / "project"
    convert_cli(source, project, cwd=folder)
    project = project.rename(folder / "Moved project")
    shutil.rmtree(source.parent)
    return project, json.loads((project / "arrangement.json").read_text())


def audio_track(folder, name, rate, signal, *, muted=False):
    path = folder / f"{name}-{rate}.wav"
    sf.write(path, signal, rate, subtype="FLOAT")
    track = strip(name, direct=not muted, level=0 if muted else 1)
    track["audio_clips"] = [dict(sample=str(path), offset=0, start=0, end=2*len(signal)/rate,
                                gain=1, loop=False, fade_in=0, fade_out=0)]
    return track


class DeviceRoutingTests(unittest.TestCase):
    def test_enum_and_scale_automation_holds_both_channels_until_the_knot(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                tempo = 60*rate/64
                lanes = dict(scale_root=[[0, 2], [31/64, 9]], scale_mask=[[0, 2741], [47/64, 1453]])
                mode = {"mode": [[0, 0], [63/64, 2]]}
                effects = [dict(kind=kind, automation=points) for kind, points in
                           (("resonators", lanes), ("pedal_hq", mode))]
                host = daw.RenderEngine(rate, effect_automation_block(effects, tempo, rate))
                p = host.make_faust_processor("steps")
                p.set_dsp_string('process = nentry("scale_root",0,0,11,1), nentry("scale_mask",0,0,4095,1), '
                                 'nentry("mode",0,0,2,1);')
                params = {parameter["label"]: parameter for parameter in p.get_parameters_description()}
                for effect in effects:
                    automate(p, "steps", effect["kind"], params, effect["automation"],
                             tempo=tempo, rate=rate, sample_rate=rate)
                self.assertTrue(host.load_graph([(p, [])]))
                self.assertTrue(host.render(81/rate))
                audio = host.get_audio()[:, :80]
                np.testing.assert_array_equal(audio[0], np.repeat([2, 9], [31, 49]))
                np.testing.assert_array_equal(audio[1], np.repeat([2741, 1453], [47, 33]))
                np.testing.assert_array_equal(audio[2], np.repeat([0, 2], [63, 17]))

    def test_automated_combined_bus_and_detector_in_moved_project(self):
        tree = read(ROOT / "examples/Sine Send.als")
        tracks = tree.find("LiveSet/Tracks")
        key = deepcopy(tracks.find("MidiTrack"))
        key.set("Id", "8000")
        set_value(key, "DeviceChain/Mixer/Speaker", False)
        set_value(key, "DeviceChain/AudioOutputRouting/Target", "AudioOut/None")
        set_value(key, "DeviceChain/Mixer/Sends/TrackSendHolder/Send", 0)
        tracks.insert(2, key)
        main = tree.find("LiveSet/MainTrack")
        glue = insert(main, "GlueCompressor", {
            "On": True, "Threshold": -24, "Range": 70, "Makeup": 0,
            "Attack": 3, "Ratio": 2, "Release": 3, "DryWet": 1,
            "PeakClipIn": False, "Oversample": True, "SideChainListen": False,
            "SideChain/OnOff": False, "SideChain/RoutedInput/Routable/Target": "AudioIn/Track.8000/PostFxOut",
            "SideChain/RoutedInput/Volume": 1, "SideChain/DryWet": 1,
            "SideChainEq/On": True, "SideChainEq/Mode": 5, "SideChainEq/Freq": 200,
            "SideChainEq/Q": .7, "SideChainEq/Gain": 0,
        })
        envelope(main, glue, "SideChain/OnOff", 80001, "BoolEvent", [(-1, False), (.5, True)])
        envelope(main, glue, "PeakClipIn", 80002, "BoolEvent", [(-1, False), (2, True)])
        resonator = insert(main, "Resonator", {
            "On": True, "InFilterOn": False, "InFilterMode": 2, "InFilterFreq": 500,
            "ResMode": True, "ResConst": True, "ResDecay": 50, "ResColor": 90,
            "Width": 1, "DryWet": .4, "GlobalGain": 0, "ResNote": 48,
            **{f"ResOn{i}": i == 1 for i in range(1, 6)},
            **{f"ResGain{i}": 1 for i in range(1, 6)},
            **{f"ResTune{i}": 0 for i in range(1, 6)},
            **{f"ResPitch{i}": 0 for i in range(2, 6)},
        })
        envelope(main, resonator, "DryWet", 80003, "FloatEvent", [(-1, .4), (2, .6), (3, .7)])
        pedal_settings = {
            "On": False, "Type": 0, "Gain": .4, "Output": 0, "Bass": 0,
            "Mid": 0, "Treble": 0, "MidFreq": 1, "Sub": False,
            "DryWet": .3, "Oversampling": True,
        }
        pedal = insert(main, "Pedal", pedal_settings)
        insert(tracks.find("MidiTrack"), "Pedal", pedal_settings)
        envelope(main, pedal, "On", 80004, "BoolEvent", [(-1, False), (2, True)])
        envelope(main, pedal, "Type", 80005, "EnumEvent", [(-1, 0), (2, 1), (3, 2)])

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            moved, song = moved_project(folder, tree)
            glue, resonator, pedal = song["main"]["effects"]
            self.assertEqual([fx["kind"] for fx in (glue, resonator, pedal)], ["glue_sc_os", "resonators", "pedal_hq"])
            self.assertEqual(glue["sidechain"], dict(track="MidiTrack8000", tap="PostFxOut"))
            self.assertEqual(glue["automation"]["detector_external"], [[0, 0], [.5, 1]])
            self.assertNotIn("active", glue["controls"])
            self.assertNotIn("active", resonator["controls"])
            self.assertTrue(pedal["enabled"])
            self.assertEqual(pedal["automation"]["mode"], [[0, 0], [2, 1], [3, 2]])
            bypassed = song["tracks"][0]["effects"][-1]
            self.assertFalse(bypassed["enabled"])
            self.assertNotIn("active", bypassed["controls"])
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    output, stems, parts = (folder / f"{name}-{rate}{suffix}"
                                            for name, suffix in (("mix", ".wav"), ("taps", ""), ("parts", "")))
                    render_cli(moved, output, rate, "--stems", stems, "--mix-stems", parts, cwd=folder)
                    audio = sf.read(output)[0]
                    self.assertGreater(len(audio), round(song["end"] * 60 / song["tempo"] * rate))
                    self.assertGreater(np.abs(audio).max(), .01)
                    np.testing.assert_array_equal(sf.read(stems / (song["main"]["id"] + ".wav"))[0], audio)
                    np.testing.assert_array_equal(sf.read(parts / "MidiTrack8000.wav")[0], 0)
                    np.testing.assert_allclose(sum(sf.read(p)[0] for p in parts.glob("*.wav")), audio,
                                               atol=1e-5, rtol=2e-5)

    def test_glue_bus_gain_clipping_and_listen_attribution(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    self.check_glue_bus(folder, rate)

    def check_glue_bus(self, folder, rate):
        tone = np.sin(2*np.pi*440*np.arange(rate//20)/rate)
        detector = .75*np.sin(2*np.pi*97*np.arange(rate//10)/rate)
        tracks = [audio_track(folder, "a", rate, .6*tone), audio_track(folder, "b", rate, .3*tone),
                  audio_track(folder, "key", rate, detector, muted=True)]
        main = strip("Main")
        song = dict(tempo=120, end=0, main=main, returns=[], tracks=tracks)
        glue = dict(kind="glue_sc_os", sidechain=dict(track="key", tap="PostFxOut"))
        main["effects"] = [glue]

        def export(label, settings, *, tail=None):
            glue["controls"] = dict(active=1, detector_external=1, detector_mix=1, **settings)
            output, parts = folder / f"{label}-{rate}.wav", folder / f"{label}-{rate}"
            render(song, output, rate, tail=tail, mix_stems=parts)
            audio = sf.read(output)[0]
            stems = [sf.read(parts / f"{track['id']}.wav")[0] for track in tracks]
            np.testing.assert_allclose(sum(stems), audio, atol=1e-5, rtol=2e-5)
            return audio, stems

        monitor, (a, b, key) = export("reduction", dict(threshold_db=-24, attack=0, ratio=2))
        self.assertGreater(np.abs(monitor).max(), .05)
        np.testing.assert_allclose(a, 2*b, atol=2e-6)
        np.testing.assert_array_equal(key, 0)

        clipped, (a, b, key) = export("clipping", dict(range_db=0, makeup_db=12, soft_clip=1))
        self.assertGreater(np.abs(clipped).max(), .5)
        self.assertGreater(np.abs(a - 2*b).max(), .05)
        np.testing.assert_array_equal(key, 0)

        listen = dict(listen=1, detector_eq=1, detector_mode=1, detector_hz=97, detector_q=4, detector_db=6)
        automatic, (a, b, key) = export("listen", listen)
        np.testing.assert_allclose(automatic, key, atol=2e-6)
        np.testing.assert_allclose(a, 0, atol=2e-6)
        np.testing.assert_allclose(b, 0, atol=2e-6)
        self.assertGreater(np.abs(automatic[len(detector):]).max(), .01)
        tail = 1.25
        explicit, _ = export("explicit", listen, tail=tail)
        self.assertEqual(len(explicit), round((len(detector)/rate + tail)*rate))
        np.testing.assert_array_equal(automatic, explicit[:len(automatic)])
        self.assertLess(np.abs(explicit[len(automatic):]).max(), 1e-5)
        glue["sidechain"]["tap"] = "PostMixerOut"
        silent, _ = export("muted-listen", listen)
        np.testing.assert_array_equal(silent, 0)

        glue["sidechain"]["tap"] = "PostFxOut"
        glue["automation"] = {"listen": [[0, 0], [.06, 1]]}
        _, (a, b, key) = export("editable-listen", {**listen, "listen": 0})
        np.testing.assert_array_equal(key[:rate//40], 0)
        self.assertGreater(np.abs(key[rate//20:]).max(), .01)
        self.assertGreater(np.abs(a[:rate//40]).max(), .01)
        np.testing.assert_allclose(a[rate//20:], 0, atol=2e-6)
        np.testing.assert_allclose(b[rate//20:], 0, atol=2e-6)

    def test_long_resonators_tail_matches_an_extended_render(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    track = audio_track(folder, "source", rate, [[.75, 0]])
                    main = strip("Main")
                    main["effects"] = [dict(kind="resonators", controls=dict(
                        wet=1, width=1, note=36, pitch2=-12, decay=100, color=100, constant=0,
                        **{f"on{i}": int(i == 2) for i in range(1, 6)}),
                        tuning=dict(first=-12, pitches=list(range(-24, 97))))]
                    song = dict(tempo=120, end=0, tracks=[track], returns=[], main=main)
                    render(song, folder / "auto.wav", rate)
                    automatic = sf.read(folder / "auto.wav")[0]
                    self.assertGreater(np.abs(automatic[:, 0]).max(), .01)
                    np.testing.assert_array_equal(automatic[:, 1], 0)
                    render(song, folder / "extended.wav", rate, frames=len(automatic) + rate)
                    extended = sf.read(folder / "extended.wav")[0]
                    np.testing.assert_array_equal(automatic, extended[:len(automatic)])
                    self.assertLess(np.abs(extended[len(automatic):]).max(), 1e-6)

    def test_pedal_hq_dry_aligns_with_parallel_input(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    tracks = []
                    for channel, name in enumerate(("direct", "pedal")):
                        signal = np.zeros((192, 2))
                        signal[79, channel] = .625
                        tracks.append(audio_track(folder, name, rate, signal))
                    tracks[1]["effects"] = [dict(kind="pedal_hq", controls=dict(wet=0))]
                    song = dict(tempo=120, end=0, tracks=tracks, returns=[], main=strip("Main"))
                    output = folder / "aligned.wav"
                    render(song, output, rate, frames=192)
                    expected = np.zeros((192, 2))
                    expected[79] = .625
                    audio = sf.read(output)[0]
                    np.testing.assert_array_equal(np.nonzero(audio), np.nonzero(expected))
                    np.testing.assert_allclose(audio, expected, atol=2e-7, rtol=0)
