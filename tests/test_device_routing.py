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

from ableton2dawdreamer.convert import ConversionError, parse
from ableton2dawdreamer.runtime.automation import automate, effect_automation_block
from ableton2dawdreamer.runtime.render import activity_starts, render
from ableton2dawdreamer.runtime.routing import routing_plan
from tests.live_set_xml import envelope, insert, read, save, set_value, signal_set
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


class MovedProjectTest(unittest.TestCase):
    def project(self, tree, **samples):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = folder / "source"
        source.mkdir()
        for name, levels in samples.items():
            # Four beats at 96 BPM. Accept constant levels or a full envelope.
            data = np.broadcast_to(levels, (120000, 2))
            sf.write(source / f"{name}.wav", data, 48000, subtype="FLOAT")
        return moved_project(folder, tree)

    def render_project(self, project, rate):
        output = project.parent / "mix.wav"
        render_cli(project, output, rate, "--tail", "0", cwd=project.parent)
        return sf.read(output)[0]


def audio_track(folder, name, rate, signal, *, muted=False):
    path = folder / f"{name}-{rate}.wav"
    sf.write(path, signal, rate, subtype="FLOAT")
    track = strip(name, direct=not muted, level=0 if muted else 1)
    track["audio_clips"] = [dict(sample=str(path), offset=0, start=0, end=2*len(signal)/rate,
                                gain=1, loop=False, fade_in=0, fade_out=0)]
    return track


class DeviceRoutingTests(unittest.TestCase):
    def test_frozen_tail_and_reverse_return_send(self):
        tree = read(ROOT / "examples/Four Voices.als")
        tracks = tree.find("LiveSet/Tracks")
        source, a, b = tracks[2], tracks[-2], tracks[-1]
        tracks[:] = [source, a, b]
        mixer = "DeviceChain/Mixer/"
        for t in (a, b, tree.find("LiveSet/MainTrack")):
            t.find("DeviceChain/DeviceChain/Devices").clear()
        # The original Simpler sample is missing. Only the freeze file is available.
        set_value(source, "Freeze", True)
        original = source.find(".//MainSequencer/*/ArrangerAutomation/Events")
        original[:] = [original[0]]
        set_value(original[0], "CurrentEnd", 1.5)
        events = source.find("DeviceChain/FreezeSequencer/Sample/ArrangerAutomation/Events")
        clip = signal_set(2, IsWarped=True).find(".//ArrangerAutomation/Events/AudioClip")
        for marker, sec in zip(clip.find("WarpMarkers"), [0, .015625]):
            marker.set("SecTime", str(sec))
        for start, end in [(1, 1.5), (1.5, 2)]:
            event = deepcopy(clip)
            set_value(event, "CurrentStart", start)
            set_value(event, "CurrentEnd", end)
            set_value(event, "Loop/LoopStart", start - 1)
            events.append(event)
        # Source -> B -> A -> Main. B's pre-fader send bypasses its zero fader.
        for t in (source, b):
            set_value(t, "DeviceChain/AudioOutputRouting/Target", "AudioOut/None")
        set_value(source, mixer + "Volume", .5)
        set_value(b, mixer + "Volume", 0)
        for t, sends in [(source, [0, .5]), (b, [.5, 0])]:
            for holder, gain in zip(t.find(mixer + "Sends"), sends):
                set_value(holder, "Send", gain)
        tree.find("LiveSet/SendsPre")[0].set("Value", "true")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "source/probe.als"
            save(tree, path)
            with self.assertRaisesRegex(ConversionError, "missing sample Signal.wav"):
                parse(path)
            audio = np.linspace(-.25, .25, 24000, dtype=np.float32)
            sf.write(root / "source/Signal.wav", audio, 48000, subtype="FLOAT")
            project, song = moved_project(root, tree)
            self.assertEqual(song["end"], 1.5)
            self.assertEqual(len(list((project / "samples").iterdir())), 1)
            for rate in (44100, 48000):
                render_cli(project, root / "mix.wav", rate, cwd=root)
                mix = sf.read(root / "mix.wav")[0]
                self.assertEqual(len(mix), rate)
                np.testing.assert_allclose(mix[rate//2::rate//4, 0], [-.03125, 0], atol=2e-5)
                self.assertAlmostEqual(mix[-1, 1], .03125, delta=2e-5)
                render_cli(project, root / "cut.wav", rate, "--tail", "0", cwd=root)
                np.testing.assert_array_equal(sf.read(root / "cut.wav")[0], mix[:3*rate//4])

    def test_return_feedback_and_missing_freeze(self):
        tree = read(ROOT / "examples/Four Voices.als")
        tracks = tree.find("LiveSet/Tracks")
        tracks[:] = [tracks[0], *tracks[-2:]]
        for t, slot in zip(tracks[1:], (1, 0)):
            set_value(t.find("DeviceChain/Mixer/Sends")[slot], "Send", .5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "probe.als"
            save(tree, path)
            with self.assertRaisesRegex(ConversionError, "routing cycle.*ReturnTrack"):
                parse(path)
            set_value(tracks[0], "Freeze", True)
            save(tree, path)
            with self.assertRaisesRegex(ConversionError, "missing Arrangement freeze audio"):
                parse(path)

    def check_auto_tail(self, song, folder, rate):
        render(song, folder / "auto.wav", rate)
        automatic = sf.read(folder / "auto.wav")[0]
        render(song, folder / "extended.wav", rate, frames=len(automatic) + rate)
        extended = sf.read(folder / "extended.wav")[0]
        np.testing.assert_array_equal(automatic, extended[:len(automatic)])
        self.assertLess(np.abs(extended[len(automatic):]).max(), 1e-6)
        return automatic

    def control_probe(self, rate, effects, dsp, frames, block=None):
        tempo = 60 * rate / 64
        host = daw.RenderEngine(rate, block or effect_automation_block(effects, tempo, rate))
        processor = host.make_faust_processor("probe")
        processor.set_dsp_string(dsp)
        params = {p["label"]: p for p in processor.get_parameters_description()}
        for effect in effects:
            automate(processor, "probe", effect["kind"], params, effect["automation"],
                     tempo=tempo, rate=rate, sample_rate=rate)
        self.assertTrue(host.load_graph([(processor, [])]))
        self.assertTrue(host.render((frames+1)/rate))
        return host.get_audio()[:, :frames]

    def test_enum_and_scale_automation_holds_both_channels_until_the_knot(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                lanes = dict(scale_root=[[0, 2], [31/64, 9]], scale_mask=[[0, 2741], [47/64, 1453]])
                mode = {"mode": [[0, 0], [63/64, 2]]}
                effects = [dict(kind=kind, automation=points) for kind, points in
                           (("resonators", lanes), ("pedal_hq", mode))]
                audio = self.control_probe(rate, effects,
                    'process = nentry("scale_root",0,0,11,1), nentry("scale_mask",0,0,4095,1), '
                    'nentry("mode",0,0,2,1);', 80)
                np.testing.assert_array_equal(audio[0], np.repeat([2, 9], [31, 49]))
                np.testing.assert_array_equal(audio[1], np.repeat([2741, 1453], [47, 33]))
                np.testing.assert_array_equal(audio[2], np.repeat([0, 2], [63, 17]))

    def test_drum_buss_damping_automation_uses_geometric_midpoint(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                effect = dict(kind="drum_buss", automation={"damp_hz": [[0, 500], [1, 20000]]})
                audio = self.control_probe(rate, [effect], 'process = hslider("damp_hz",500,500,20000,.001);',
                                           65, block=1)
                np.testing.assert_allclose(audio[0, [0, 32, 64]], [500, np.sqrt(500*20000), 20000],
                                           atol=.001, rtol=0)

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
                    automatic = self.check_auto_tail(song, folder, rate)
                    self.assertGreater(np.abs(automatic[:, 0]).max(), .01)
                    np.testing.assert_array_equal(automatic[:, 1], 0)

    def test_automated_drum_buss_tube_erosion_return(self):
        tree = read(ROOT / "examples/Sine Send.als")
        shared = tree.find("LiveSet/Tracks/ReturnTrack")
        shared.find("DeviceChain/DeviceChain/Devices").clear()
        drum = insert(shared, "DrumBuss", dict(On=False, EnableCompression=False, DriveAmount=.23,
                      DriveType=0, CrunchAmount=.11, DampingFrequency=8000, TransientShaping=.2,
                      BoomFrequency=51, BoomAmount=.24, BoomDecay=.65, BoomAudition=False,
                      InputTrim=.8, OutputGain=.7, DryWet=.68))
        tube = insert(shared, "Tube", dict(On=False, Type=0, PreDrive=3, PostDrive=-2, Bias=.28, AutoBias=1,
                      AutoBiasAttack=5, AutoBiasRelease=35, Tone=.3, DryWet=.58, Oversampling=1))
        erosion = insert(shared, "Erosion2", dict(On=False, Amount=.45, Frequency=2700, FilterWidth=.7,
                         NoiseBlend=1, StereoWidth=.8))
        for target, device in enumerate((drum, tube, erosion), 80001):
            envelope(shared, device, "On", target, "BoolEvent", [(-1, False), (.611, True), (2.41, False), (3, True)])
        envelope(shared, drum, "InputTrim", 80004, "FloatEvent", [(-1, .8), (.8, .8), (4, .45)])
        envelope(shared, tube, "Type", 80005, "EnumEvent", [(-1, 0), (2.1, 2)])
        envelope(shared, erosion, "Frequency", 80006, "FloatEvent", [(-1, 2700), (4, 8100)])

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            project, song = moved_project(folder, tree)
            effects = song["returns"][0]["effects"]
            self.assertEqual([fx["kind"] for fx in effects], ["drum_buss", "dynamic_tube_hq", "erosion"])
            for effect, label in zip(effects, ("trim", "mode", "frequency_hz"), strict=True):
                self.assertTrue(effect["enabled"])
                self.assertEqual(set(effect["automation"]), {"active", label})
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    output, taps, parts = folder / "mix.wav", folder / f"taps-{rate}", folder / f"parts-{rate}"
                    render_cli(project, output, rate, "--stems", taps, "--mix-stems", parts, cwd=folder)
                    audio = sf.read(output)[0]
                    returned = sf.read(taps / (song["returns"][0]["id"] + ".wav"))[0]
                    stems = [sf.read(parts / (track["id"] + ".wav"))[0] for track in song["tracks"]]
                    self.assertGreater(np.max(abs(returned)), .005)
                    np.testing.assert_allclose(sum(stems), audio, atol=1e-5, rtol=2e-5)
                    render_cli(project, folder / "repeat.wav", rate, cwd=folder)
                    np.testing.assert_array_equal(audio, sf.read(folder / "repeat.wav")[0])

    def test_low_drum_buss_audition_tail_matches_an_extended_render(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    frames = round(.15 * rate)
                    signal = .6 * np.sin(2*np.pi*30*np.arange(frames)/rate) * np.hanning(frames)
                    track = audio_track(folder, "boom", rate, signal)
                    track["effects"] = [dict(kind="drum_buss", controls=dict(boom=1, boom_hz=30, decay=1,
                                                                           audition=1, wet=1))]
                    song = dict(tempo=120, end=0, tracks=[track], returns=[], main=strip("Main"))
                    automatic = self.check_auto_tail(song, folder, rate)
                    self.assertGreater(np.abs(automatic[frames:]).max(), .001)

    def test_erosion_zero_amount_and_bypass_with_latency_compensation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    signal = np.zeros((384, 2))
                    signal[[47, 155, 173, 193, 213, 283], :] = [.4, -.6]
                    track = audio_track(folder, "impulses", rate, signal)
                    song = dict(tempo=120, end=0, tracks=[track], returns=[], main=strip("Main"))

                    def run(*effects):
                        track["effects"] = effects
                        output = folder / "mix.wav"
                        render(song, output, rate, frames=len(signal))
                        return sf.read(output)[0]

                    erosion = dict(kind="erosion", controls=dict(amount=0))
                    dry = run()
                    np.testing.assert_array_equal(run(dict(erosion, enabled=False)), dry)
                    np.testing.assert_array_equal(run(dict(erosion, controls=dict(amount=0, active=0))), dry)
                    expected = dry if rate == 48000 else sum(weight * np.roll(dry, delay, axis=0) for delay, weight in
                                                           zip((-1, 0, 1, 2), (-.064, .912, .168, -.016)))
                    np.testing.assert_allclose(run(erosion), expected, atol=5e-6, rtol=0)

                    erosion["automation"] = {"active": [[0, 0], [2*181/rate, 1]]}
                    aligned = run(erosion)
                    np.testing.assert_array_equal(aligned[:181], dry[:181])
                    if rate == 44100:
                        self.assertGreater(np.max(abs(aligned[200:240] - dry[200:240])), .001)
                    pedal = dict(kind="pedal_hq", controls=dict(wet=0))
                    np.testing.assert_array_equal(run(pedal, erosion), aligned)

    def test_silent_mixer_paths_do_not_reset_the_main_erosion_clock(self):
        silent = [[0, 0], [8, 0]]
        source = strip("source") | dict(audio_clips=[dict(start=5, end=6)])
        send = strip("send", direct=False) | dict(audio_clips=[dict(start=2, end=7)], sends={"muted": .8, "return": .8},
                                                  send_automation={"return": silent})
        muted_track = strip("muted-track") | dict(audio_clips=[dict(start=1, end=7)], automation={"level": silent})
        tracks = [source, send, muted_track]
        for muted in (strip("muted", level=0), strip("muted") | {"automation": {"level": silent}}):
            plan = routing_plan(dict(tracks=tracks, returns=[muted, strip("return")], main=strip("main")))
            clocks = dict(activity_starts({}, plan, 100))
            self.assertNotIn("return", clocks)
            self.assertEqual(clocks["muted"], [2])
            self.assertEqual(clocks["main"], [5])

    def test_hq_dry_aligns_with_parallel_input(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    tracks = []
                    for channel, name in enumerate(("direct", "pedal")):
                        signal = np.zeros((192, 2))
                        signal[79, channel] = .625
                        tracks.append(audio_track(folder, name, rate, signal))
                    song = dict(tempo=120, end=0, tracks=tracks, returns=[], main=strip("Main"))
                    output = folder / "aligned.wav"
                    expected = np.zeros((192, 2))
                    expected[79] = .625
                    for kind in ("pedal_hq", "dynamic_tube_hq"):
                        with self.subTest(kind=kind):
                            tracks[1]["effects"] = [dict(kind=kind, controls=dict(wet=0))]
                            render(song, output, rate, frames=192)
                            audio = sf.read(output)[0]
                            np.testing.assert_array_equal(np.nonzero(audio), np.nonzero(expected))
                            np.testing.assert_allclose(audio, expected, atol=2e-7, rtol=0)
