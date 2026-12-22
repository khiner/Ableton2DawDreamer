"""Rack routing and automation."""
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import ConversionError, automation, convert, parse
from ableton2dawdreamer.portable import encode_assets, resolve_assets
from ableton2dawdreamer.runtime.automation import activator_curve, selector_curves
from ableton2dawdreamer.runtime.instruments import mono_control_buffer
from ableton2dawdreamer.runtime.macros import mapped, prepare
from ableton2dawdreamer.runtime.midi import apply_midi
from ableton2dawdreamer.runtime.racks import branches, selector_gain
from tests import FIXTURES
from tests.live_set_xml import envelope, field, rack, read, saved_device, set_value, signal_set
from tests.test_device_routing import MovedProjectTest
from tests.test_conversion import write_live_set
from tests.test_render import note_phases, render_audio, render_cli

SET = FIXTURES / "devices/Nested Racks.als"


def analog_song(notes, **settings):
    song = parse(SET)
    track = song["tracks"][0]
    patch = track["instrument"]["chains"][0]["instrument"]
    patch.update(settings)
    track.update(instrument=patch, notes=notes)
    return song


def isolated_analog(**settings):
    tree = read(SET)
    analog = tree.find(".//UltraAnalog")
    tree.find(".//Devices/InstrumentGroupDevice/..")[:] = [analog]
    set_value(analog, "SignalChain2/OscillatorToggle", False)
    for field, value in {"Envelope.1/AmpMod": 0, "Envelope.1/SustainLevel": 1,
                         "Envelope.1/ReleaseTime": .1, **settings}.items():
        set_value(analog, "SignalChain1/"+field, value)
    return tree


def render_tree(tree, note=None, seconds=None):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rack.als"
        write_live_set(tree, path)
        song = parse(path)
        if note is not None:
            song["tracks"][0]["notes"] = [note]
        for rate in (44100, 48000):
            options = {"frames": seconds*rate} if seconds is not None else {"tail": 0}
            yield rate, render_audio(song, rate, **options), song["tracks"][0]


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

    def test_track_pedal_and_bend_reach_both_rack_chains(self):
        tree = read(FIXTURES / "instrument_probes/Operator Pitch Bend.als")
        track = tree.find(".//MidiTrack")
        rack = read(SET).find(".//InstrumentGroupDevice")
        synth, layer = rack.find("Branches")
        # Keep the first chain's octave-up MIDI effect before Analog.
        synth.find(".//MidiToAudioDeviceChain/Devices")[1:] = [
            isolated_analog(OscillatorWaveShape=0, FilterToggle=False, LFOToggle=False).find(".//UltraAnalog")]
        drift = read(FIXTURES / "devices/Drift.als").find(".//Drift")
        set_value(drift, "Global_PitchBendRange", 7)
        for edge in ("Max", "CrossfadeMax"):
            set_value(layer, "ZoneSettings/KeyRange/" + edge, 127)
        layer.find(".//MidiToAudioDeviceChain/Devices")[:] = [drift]
        track.find("DeviceChain/DeviceChain/Devices")[:] = [rack]
        track.find(".//MidiNoteEvent").set("Duration", ".75")
        envelopes = track.find(".//MidiClip/Envelopes/Envelopes")
        pedal = deepcopy(envelopes[0])
        pedal.set("Id", "1")
        set_value(pedal, "EnvelopeTarget/PointeeId", track.find(".//ControllerTargets.66").get("Id"))
        for point, value in zip(pedal.find("Automation/Events"), (127, 127, 127, 127, 127, 0, 0, 0), strict=True):
            point.set("Value", str(value))
        envelopes.append(pedal)
        for rate, audio, routed in render_tree(tree):
            self.assertEqual(set(routed["midi_controllers"]), {"pitch_bend", "cc64"})
            # Both notes released at beat .75, bent at 1, lifted at 2.
            peak = abs(np.fft.rfft(audio[rate*3//5:rate*9//10, 0], n=rate))
            for hz in (659, 988):
                self.assertGreater(peak[hz-1:hz+2].max(), 50)
            self.assertLess(abs(audio[rate*7//4:, 0]).max(), .001)

    def test_nested_operator_keeps_clip_bend(self):
        source = FIXTURES / "instrument_probes/Operator Pitch Bend.als"
        tree = read(source)
        devices = tree.find(".//MidiTrack/DeviceChain/DeviceChain/Devices")
        for _ in range(2):
            rack = read(SET).find(".//InstrumentGroupDevice")
            rack.find("Branches")[:] = [rack.find("Branches/InstrumentBranch")]
            rack.find(".//MidiToAudioDeviceChain/Devices")[:] = [devices[0]]
            devices[0] = rack
        for rate, audio, _ in render_tree(tree):
            reference = sf.read(FIXTURES / "audio" / str(rate) / "Operator Pitch Bend.aif")[0]
            self.assertLess(np.linalg.norm(audio-reference)/np.linalg.norm(reference), .002)

    def test_analog_retrigger_phase_and_tremolo(self):
        tree = isolated_analog(OscillatorWaveShape=0, FilterToggle=False, LFOToggle=True,
                               LFOGateReset=True, LFOSpeed=.5, AmplifierLFOAmpMod=1)
        # Complex A4 amplitude measured in Live 12.4.17, 125 ms into the note.
        expected = {44100: .02951-.04935j, 48000: -.01372-.05859j}
        for rate, stereo, _ in render_tree(tree, (69, 100, 12.25, 3), seconds=8):
            audio = stereo[:, 0]
            start = round(6.25*rate)
            carrier = 2*np.fft.rfft(audio[start:start+rate])[440]/rate
            self.assertLess(abs(carrier-expected[rate]), .001)
            self.assertAlmostEqual(abs(audio).max(), .12695, delta=.002)

    def test_analog_repeated_keys_during_release(self):
        song = parse(SET)
        starts = [.25 + i*.625 + (i % 3)*.00685 for i in range(6)]
        # The rack transposes A3 to A4. Live keeps the phase of the releasing
        # oscillator across these off-grid attacks, measured 25–100 ms in.
        song["tracks"][0]["notes"] = [(57, 127, beat, .232) for beat in starts]
        for rate, expected in [(44100, [-.537, -.128, .280, -2.589, -2.117, -1.709]),
                               (48000, [-1.141, -.934, -.726, 2.497, 2.762, 2.969])]:
            x = render_audio(song, rate, frames=2*rate)[:, 0]
            np.testing.assert_array_equal(render_audio(song, rate, frames=rate)[:, 0], x[:rate])
            window = np.arange(int(.075*rate))
            carrier = np.exp(-2j*np.pi*440*window/rate)
            phases = [np.angle(x[int((t/2+.025)*rate)+window] @ carrier) for t in starts]
            np.testing.assert_allclose(phases, expected, atol=.05)

    def test_analog_idle_voices_resume_after_eight_attacks(self):
        hits = [(36 + 2*(i % 3), 86, .25 + 1.24*i, .61) for i in range(12)]
        song = analog_song(hits)
        for rate in (44100, 48000):
            x = render_audio(song, rate, frames=8*rate)[:, 0]
            # Live keeps all four attacks per key at the same level. At 48 kHz
            # each C2 advances 57 degrees, including the silent part of its cycle.
            notes = np.stack([x[round(t*rate/2) + np.arange(rate//5)] for _, _, t, _ in hits])
            levels = notes.std(axis=1).reshape(4, 3)
            self.assertGreater(levels.min(), .001)
            np.testing.assert_allclose(levels / levels[0], 1, atol=.05)
            if rate == 48000:
                c = notes[::3] @ np.exp(-2j*np.pi*65.37*np.arange(rate//5)/rate)
                np.testing.assert_allclose(np.angle(c[1:]/c[:-1], deg=True), 57, atol=4)

    def test_analog_tick_clock_pauses_between_notes(self):
        notes = [(60, 100, .25 + 1.566*i, .31) for i in range(6)]
        song = analog_song(notes)
        song["tracks"][0]["instrument"]["controls"].update(wave1=0, filterOn1=0)
        # Live's 44- and 48-frame clocks skip different numbers of idle blocks.
        for rate, expected in [(44100, [-38, 109, -45, -71, -132, 74]),
                               (48000, [-60, 59, -89, -2, -149, -62])]:
            x = render_audio(song, rate, frames=5*rate)[:, 0]
            np.testing.assert_allclose(note_phases(x, rate, notes, .025, .07), expected, atol=3, rtol=0)

    def test_analog_retunes_sleeping_voices(self):
        keys = [38, 51, 64, 44, 57, 70, 50, 63]
        notes = [(key, 100, .25 + .828*i, .168) for i, key in enumerate(keys)]
        song = analog_song(notes, voices=2)
        # Live 12.4.17 fundamental phases 25–75 ms into each attack.
        # Each voice sleeps between keys. The second oscillator stays on saw.
        for wave, rate, expected in [
            (0, 44100, [-55, -47, -32, 125, -169, 30, 64, 103]),
            (0, 48000, [-63, -58, -39, 77, 120, 4, -42, -5]),
            (2, 44100, [17, 20, -134, 147, 69, 112, 144, 128]),
            (2, 48000, [11, 12, -107, 114, 45, 157, 143, 65]),
        ]:
            song["tracks"][0]["instrument"]["controls"]["wave1"] = wave
            x = render_audio(song, rate, frames=4*rate)[:, 0]
            np.testing.assert_allclose(note_phases(x, rate, notes, .025, .05), expected, atol=2, rtol=0)

    def test_analog_subsample_pulse_keeps_pitch(self):
        tree = isolated_analog(OscillatorWaveShape=2, OscillatorPulseWidth=0, FilterToggle=False)
        for rate, stereo, _ in render_tree(tree, (108, 100, .25, 1.5), seconds=1):
            x = stereo[rate//4:3*rate//4, 0]
            spectrum = np.fft.rfft((x-x.mean())*np.hanning(len(x)))
            self.assertAlmostEqual(2*abs(spectrum).argmax(), 4186, delta=5)

    def test_analog_native_and_reused_voice_start_on_same_frame(self):
        # Both snapped attacks (14396 and 15664) round just below the
        # frame boundary when converted to seconds and back.
        for rate in (44100, 48000):
            song = analog_song([(64, 107, .653, 1)], voices=1)
            native = render_audio(song, rate, frames=rate//2)
            # A later note forces the explicit, frame-based voice scheduler.
            song["tracks"][0]["notes"].append((67, 107, 2.653, 1))
            explicit = render_audio(song, rate, frames=rate//2)
            np.testing.assert_allclose(native, explicit, atol=.001)

    def test_analog_narrow_pulse_edges(self):
        tree = isolated_analog(OscillatorWaveShape=2, OscillatorPulseWidth=.05, FilterToggle=False)
        # Live 12.4.17, 25–75 ms after note-on. Phase tracks the initial
        # period ramp and the eighth harmonic resolves the two-frame pulse.
        for rate, stereo, _ in render_tree(tree, (96, 100, .25, 1), seconds=1):
            i = round(.15*rate) + np.arange(round(.05*rate))
            carrier = np.exp(-2j*np.pi*2093*(i/rate-.125))
            x = stereo[i, 0]*np.hanning(len(i))
            phase, ratio = {44100: (-72.69, .355), 48000: (173.21, .401)}[rate]
            self.assertAlmostEqual(np.angle(x @ carrier, deg=True), phase, delta=1)
            self.assertAlmostEqual(abs(x @ carrier**8)/abs(x @ carrier), ratio, delta=.005)

    def test_analog_pulse_dc_decay(self):
        tree = isolated_analog(OscillatorWaveShape=2, OscillatorPulseWidth=.5, FilterToggle=False)
        for rate, stereo, _ in render_tree(tree, (68, 100, .25, 10), seconds=5):
            window = np.hanning(rate//4)
            early = stereo[rate//4:rate//2, 0]
            late = stereo[4*rate:4*rate+len(window), 0]
            offset, decay = {44100: (.138, 2.325), 48000: (.435, 2.506)}[rate]
            self.assertAlmostEqual(np.average(early, weights=window)/np.sqrt(np.mean(early**2)), offset, delta=.005)
            self.assertAlmostEqual((early @ window)/(late @ window), decay, delta=.06)

    def test_analog_steep_bandpass(self):
        tree = isolated_analog(FilterType=3, FilterQFactor=.6, FilterCutoffFrequency=.5,
                               FilterEnvCutoffMod=0, FilterDrive=0)
        for rate, audio, _ in render_tree(tree, (36, 100, .25, 1.25), seconds=2):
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
            audio = render_audio(song, 48000)
            self.assertGreater(np.std(audio[:, 0]-audio[:, 1]), .001)
            self.assertGreater(abs(audio[27000:30000]).max(), .001)
            self.assertLess(abs(audio[-10:]).max(), .001)
            set_value(patch, "SignalChain2/FilterType", 10)
            write_live_set(tree, path)
            with self.assertRaisesRegex(ConversionError, "Synth.*FilterType"):
                parse(path)


def bind(owner, path, macro, low, high):
    node = owner.find(path)
    field(node, "KeyMidi/Channel", 16)
    field(node, "KeyMidi/NoteOrController", macro)
    bounds = "MidiCCOnOffThresholds" if path == "Speaker" else "MidiControllerRange"
    field(node, bounds + "/Min", low)
    field(node, bounds + "/Max", high)


def make_set(group):
    tree = signal_set(4, **{"Loop/LoopEnd": 2.5, "Loop/OutMarker": 2.5})
    track = tree.find(".//AudioTrack")
    track.find("DeviceChain/DeviceChain/Devices").append(group)
    field(group, "MacroControls.15/Manual", 0)
    envelope(track, group, "MacroControls.15", 810000, "FloatEvent", [(-63072000, 0), (0, 0), (4, 127)])
    return tree, track


class RackAutomation(MovedProjectTest):
    def test_nested_midi_effects_and_parallel_dry_chain(self):
        def midi_rack(*devices):
            group = saved_device("MidiEffectGroupDevice", dict(On=True, ChainSelector=0))
            for i, device in enumerate(devices):
                branch = saved_device("MidiEffectBranch", {"MixerDevice/Speaker": True})
                branch.set("Id", str(i))
                for zone in ("ZoneSettings/KeyRange", "ZoneSettings/VelocityRange", "BranchSelectorRange"):
                    for key in ("Min", "CrossfadeMin", "CrossfadeMax", "Max"):
                        field(branch, zone+"/"+key, 127 if key.endswith("Max") else 0)
                if device is not None:
                    field(branch, "DeviceChain/MidiToMidiDeviceChain/Devices", "").append(device)
                field(group, "Branches", "").append(branch)
            return group

        tree = read(FIXTURES / "devices/Pitch.als")
        track = tree.find("LiveSet/Tracks/MidiTrack")
        devices = track.find("DeviceChain/DeviceChain/Devices")
        outer = midi_rack(midi_rack(devices[0]), None)
        devices[0] = outer
        wet = outer.find("Branches")[0]
        set_value(wet, "ZoneSettings/KeyRange/CrossfadeMin", 79)
        set_value(wet, "ZoneSettings/VelocityRange/Min", 80)
        set_value(wet, "ZoneSettings/VelocityRange/CrossfadeMin", 80)
        field(outer, "MacroControls.0/Manual", 0)
        bind(outer, "ChainSelector", 0, 0, 127)
        for key in ("CrossfadeMax", "Max"):
            set_value(wet, "BranchSelectorRange/"+key, 63)
        project, song = self.project(tree)

        def notes():
            t = prepare(song)["tracks"][0]
            return apply_midi(t["notes"], t["midi"], song["tempo"], include_release_velocity=True)

        expected = [(81, 88, 1, .5, 127), (69, 100, 1, .5, 127), (69, 60, 3, .5, 127)]
        self.assertEqual(notes(), expected)
        song["tracks"][0]["midi"][0]["macros"]["1"]["value"] = 127
        self.assertEqual(notes(), expected[1:])
        for rate in (44100, 48000):
            audio = self.render_project(project, rate)
            spectrum = abs(np.fft.rfft(audio[rate//2:3*rate//4, 0]))
            self.assertGreater(min(spectrum[110], spectrum[220]), 1)

    def test_moved_nested_macro_fans_out_and_inverts(self):
        utility = read(FIXTURES / "devices/Utility.als").find(".//StereoGain")
        inner = rack((1, [utility]))
        outer = rack((1, [inner]))
        bind(outer, "ChainSelector", 15, 0, 127)
        for key in ("CrossfadeMin", "CrossfadeMax", "Max"):
            set_value(outer, "Branches/*/BranchSelectorRange/" + key, 127)
        field(inner, "MacroControls.7/Manual", 0)
        bind(inner, "MacroControls.7", 15, 127, 0)
        bind(utility, "Gain", 7, .25, 1)
        bind(utility, "Balance", 7, -.5, .5)
        mixer = outer.find("Branches/*/MixerDevice")
        set_value(mixer, "Speaker", False)
        bind(mixer, "Speaker", 15, 32, 95)
        tree, _ = make_set(outer)
        project, song = self.project(tree, Signal=.125)
        chain = song["tracks"][0]["effects"][0]["chains"][0]
        lanes = chain["effects"][0]["chains"][0]["effects"][0]["automation"]
        self.assertEqual(lanes["level"][-1], [4, .25])
        self.assertEqual(lanes["balance"][-1], [4, -.5])
        for rate in (44100, 48000):
            audio = self.render_project(project, rate)
            self.assertEqual(len(audio), rate*5//2)
            np.testing.assert_allclose(audio[[rate//4, 2*rate]], 0, atol=1e-7)
            # Just past halfway, the selector has reached 64 of 127. The
            # inverted macro drives both Utility controls through their ranges.
            angle = (1.5 - .504) * math.pi/4
            gain = .125 * .25**.504 * math.sin(math.pi/2 * 65/128)
            expected = gain * math.sqrt(2) * np.array([math.cos(angle), math.sin(angle)])
            np.testing.assert_allclose(audio[round(rate*1.26)], expected, atol=.0001)

    def test_variation_and_menu_in_moved_project(self):
        utility = read(FIXTURES / "devices/Utility.als").find(".//StereoGain")
        inner = rack((1, [utility]))
        outer = rack((1, [inner]))
        tree, _ = make_set(outer)
        field(outer, "MacroDisplayNames.15", "Channels")
        field(outer, "MacroControls.15/KeyMidi/Channel", 1)
        field(outer, "MacroControls.15/KeyMidi/NoteOrController", 4)
        field(outer, "MacroControls.1/Manual", 127)
        field(inner, "MacroControls.0/Manual", 0)
        bind(inner, "MacroControls.0", 15, 127, 0)
        bind(utility, "ChannelMode", 0, 0, 2)
        bind(outer.find("Branches/*/MixerDevice"), "Volume", 1, 0, 1)
        snap = "MacroVariations/MacroSnapshots/MacroSnapshot/"
        for key, val in {"SnapshotName": "Left", "MacroHasValue.15": True, "MacroValues.15": 127,
                         "MacroHasValue.1": False, "MacroValues.1": 0}.items():
            field(outer, snap+key, val)
        project, song = self.project(tree, Signal=[.125, .25])
        group = song["tracks"][0]["effects"][0]
        knob = group["macros"]["16"]
        self.assertEqual(knob["name"], "Channels")
        self.assertEqual(knob["cc"], dict(channel=2, number=4, range=[0, 127]))
        self.assertEqual(group["variations"][0]["values"], {"16": 127})
        left, right, stereo = [.075, .075], [.15, .15], [.075, .15]
        for variation, expected in [(None, [right, stereo, stereo, left]), ("Left", [left]*4)]:
            group["variation"] = variation
            (project / "arrangement.json").write_text(json.dumps(song))
            for rate in (44100, 48000):
                audio = self.render_project(project, rate)
                frames = ((np.arange(4)+.5)*60*rate/song["tempo"]).astype(int)
                np.testing.assert_allclose(audio[frames], expected, atol=1e-6)
        group["variation"] = "Missing"
        with self.assertRaisesRegex(ValueError, "variation"):
            prepare(song)
        del group["variation"], knob["automation"]
        knob["value"] = 128
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare(song)

    def test_inverted_menu_crossings_and_jumps(self):
        link = dict(device="Pedal", enum=True, range=[2, 0])
        self.assertEqual(mapped(link, "type", [[0, 0], [4, 127], [4, 0]]),
                         [[0, 2], [1, 1], [3, 0], [4, 2]])

    def test_static_macro_and_conflicting_or_unknown_targets(self):
        group = rack((1, []))
        mixer = group.find("Branches/*/MixerDevice")
        _, track = make_set(group)
        field(group, "MacroControls.2/Manual", 32)
        bind(mixer, "Panorama", 2, 1, -1)
        automation(track)
        self.assertAlmostEqual(float(mixer.find("Panorama").get("Value")), 1-64/127)
        bind(mixer, "Panorama", 15, 1, -1)
        envelope(track, mixer, "Panorama", 810001, "FloatEvent", [(-1, 0), (0, 1)])
        with self.assertRaisesRegex(ValueError, "duplicate automation"):
            automation(track)
        track.find("AutomationEnvelopes/Envelopes").remove(track.find(".//AutomationEnvelope[@Id='810001']"))
        field(mixer, "Unknown/Manual", 0)
        bind(mixer, "Unknown", 15, 0, 1)
        with self.assertRaisesRegex(ValueError, "unsupported automated mapping to Unknown"):
            automation(track)

    def test_selector_admits_note_on_and_preserves_held_notes(self):
        group = parse(SET)["tracks"][0]["instrument"]
        chain = group["chains"][0]
        group.update(chains=[chain], selector_lane=[[0, 0, [.3, 0, .7, 1]], [1, 127], [2, 0]])
        chain.update(midi=[], keys=[0, 0, 127, 127], velocities=[1, 1, 127, 127], selector=[0, 0, 63, 63])
        notes = [(60, 90, 0, 3), (62, 90, .75, .5), (64, 90, 2, 1)]
        self.assertEqual(list(branches(group, notes, 120, 4, None))[0][1], notes[::2])

    def test_audio_selector_spill_and_activator_timing(self):
        group = rack((1, []))
        _, track = make_set(group)
        mixer = group.find("Branches/*/MixerDevice")
        envelope(track, mixer, "Speaker", 810002, "BoolEvent", [(-1, True), (1, False)])
        lanes = automation(track)
        self.assertEqual(lanes[mixer]["activator"], [[0, 1], [1, 0]])
        audio = dict(kind="audio_rack", selector_lane=[[0, 9.5], [1, 9.5], [1, 127]], quantize_selector=True)
        for rate in (44100, 48000):
            tick, slew = rate//2, round(.001*rate)
            gate = activator_curve(lanes[mixer], rate, 120)
            before, after = selector_curves(audio, [10, 10, 40, 40], rate, 120)
            self.assertIsNone(after)  # A hard zone stops input and lets echoes decay.
            np.testing.assert_array_equal(gate, before)
            np.testing.assert_allclose(gate[[tick, tick+slew//2, tick+slew]], [1, .5, 0])
            _, fade = selector_curves(audio, [10, 12, 35, 40], rate, 120)
            np.testing.assert_allclose(fade[[0, -1]], [math.sin(math.pi/6), 0])

    def test_overlapping_switches_and_independent_fade_clocks(self):
        for rate in (44100, 48000):
            slew = round(.001*rate)
            start = 200
            reopen = start + 3*slew + slew//2

            def beat(frame):
                return (frame - .25) * 2 / rate

            # An off-on-off burst during the first fade must stay off.
            points = [[0, 1], [beat(start), 0], [beat(start+10), 1], [beat(start+20), 0],
                      [beat(reopen), 1]]
            gate = activator_curve({"activator": points}, rate, 120)
            np.testing.assert_array_equal(gate[start+slew:reopen+1], 0)
            self.assertEqual(gate[reopen+slew//2], .5)

            lane = [[0, 0], [beat(start), 0], [beat(start), 127], [beat(reopen), 127], [beat(reopen), 0]]
            group = dict(kind="audio_rack", selector_lane=lane)
            before, after = selector_curves(group, [0, 0, 32, 63], rate, 120)
            # Output fades up immediately. The input waits half a ramp for its next tick.
            check = reopen + 3*slew//4
            self.assertEqual(before[check], .25)
            self.assertEqual(after[check], .75)
