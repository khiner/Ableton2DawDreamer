"""Arrangement MIDI From, MIDI To and sidechain taps."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import ConversionError, parse
from ableton2dawdreamer.runtime.routing import MidiRouting, routing_plan, solo_mix
from tests import FIXTURES
from tests.live_set_xml import clip_envelope, read, save, set_value, signal_set
from tests.test_device_routing import moved_project
from tests.test_render import render_cli


class MidiTracks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tree = signal_set(5)
        self.tracks = self.tree.find("LiveSet/Tracks")
        self.tracks.clear()

    def track(self, key, *, source="None", target=None, mode=0, armed=False, shift=0, voice=True):
        t = read(FIXTURES / "devices/Pitch.als").find(".//MidiTrack")
        t.set("Id", str(key))
        t.find("DeviceChain/Mixer/Sends").clear()
        set_value(t, "DeviceChain/MidiInputRouting/Target", "MidiIn/" + source)
        set_value(t, "DeviceChain/MainSequencer/MonitoringEnum", mode)
        set_value(t, "DeviceChain/MainSequencer/Recorder/IsArmed", armed)
        set_value(t, ".//MidiPitcher/Pitch", shift)
        set_value(t, ".//Operator/Globals/PitchBendRange", 12)
        if target:
            set_value(t, "DeviceChain/MidiOutputRouting/Target", f"MidiOut/Track.{target}/TrackIn")
        if not voice:
            set_value(t, "DeviceChain/AudioOutputRouting/Target", "AudioOut/None")
            del t.find("DeviceChain/DeviceChain/Devices")[1:]
        self.tracks.append(t)
        return t

    def routes(self):
        path = self.root / "tracks.als"
        save(self.tree, path)
        song = parse(path)
        return MidiRouting(song["tracks"], song["tempo"], song["end"], 48000)

    def test_solo_follows_only_midi_to_and_isolates_the_sender(self):
        self.track(1, source="Track.2/PostFxOut")
        source = self.track(2, target=4, shift=12, voice=False)
        self.track(3, target=4, shift=-12, voice=False)
        sink = self.track(4)
        for selected, keys in [(source, {81}), (sink, {57, 81})]:
            for track in self.tracks:
                set_value(track, "DeviceChain/Mixer/SoloSink", track is selected)
            save(self.tree, self.root / "solo.als")
            song = parse(self.root / "solo.als")
            midi = MidiRouting(song["tracks"], song["tempo"], song["end"], 48000, solo=song["solo"])
            self.assertEqual({n[0] for n in midi.post_fx("MidiTrack4")[0]}, keys)
            muted = solo_mix(song, routing_plan(song), midi.solo)
            self.assertIn("MidiTrack1", muted)
            self.assertNotIn("MidiTrack4", muted)

    def test_moved_project_fanout_and_relay(self):
        # One source drives three equivalent voices. Read receivers first.
        self.track(1, source="Track.4/PreFxOut", shift=12)
        self.track(2, source="Track.4/PostFxOut")
        self.track(3, source="External.All/-1", shift=-3)
        self.track(5, source="Track.4/PostFxOut", shift=3, target=3, voice=False)
        source = self.track(4, shift=12, voice=False)
        clip = source.find(".//ArrangerAutomation/Events/MidiClip")
        for slot, points in ((0, [(0, 0), (.25, 0), (.25, -4096), (1, -4096), (1, 0)]),
                             (66, [(0, 127), (1, 127), (1, 0)])):
            clip_envelope(clip, source.find(f".//ControllerTargets.{slot}").get("Id"), points)
        project, _ = moved_project(self.root, self.tree)
        for rate in (44100, 48000):
            stems = self.root / str(rate)
            render_cli(project, self.root / "main.wav", rate, "--stems", str(stems), "--tail", "0", cwd=self.root)
            a, b, c = (sf.read(stems / f"MidiTrack{i}.wav")[0] for i in (1, 2, 3))
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, c)
            # The pedal extends the first note past .75 s, with the bend still held.
            tone = a[int(.8*rate):int(.95*rate), 0]
            self.assertAlmostEqual(np.argmax(abs(np.fft.rfft(tone, rate))), 622, delta=1)

    def test_monitor_modes_mute_and_cycles(self):
        sender = self.track(1, target=2, shift=12, voice=False)
        receiver = self.track(2, source="Track.1/PreFxOut", shift=-3)
        set_value(receiver, ".//ArrangerAutomation/Events/MidiClip//MidiKey", 72)
        for mode, armed, expected in [(0, False, [66, 78]), (1, True, [66, 69, 78]),
                                      (1, False, [69]), (2, True, [69])]:
            set_value(receiver, "DeviceChain/MainSequencer/MonitoringEnum", mode)
            set_value(receiver, "DeviceChain/MainSequencer/Recorder/IsArmed", armed)
            notes, _ = self.routes().post_fx("MidiTrack2")
            self.assertCountEqual([n[0] for n in notes if n[2] == 1], expected)
        set_value(receiver, "DeviceChain/MainSequencer/MonitoringEnum", 0)
        set_value(sender, "DeviceChain/Mixer/Speaker", False)
        self.assertEqual([n[0] for n in self.routes().inputs["MidiTrack2"][0]], [69, 69])
        set_value(sender, "DeviceChain/MidiInputRouting/Target", "MidiIn/Track.2/PostFxOut")
        with self.assertRaisesRegex(ConversionError, "MIDI routing cycle"):
            self.routes()

    def test_late_sender_preserves_the_first_wheel(self):
        self.track(3)
        for key, start, wheel in [(1, 0, 127), (2, 2, 64)]:
            sender = self.track(key, target=3, voice=False)
            clip = sender.find(".//ArrangerAutomation/Events/MidiClip")
            set_value(clip, "CurrentStart", start)
            set_value(clip, "CurrentEnd", start + 2)
            clip_envelope(clip, sender.find(".//ControllerTargets.3").get("Id"), [(0, wheel)])
        _, lanes = self.routes().inputs["MidiTrack3"]
        self.assertEqual(lanes["cc1"][:3], [[0, 1], [2, 1], [2, 64/127]])

    def test_activator_releases_only_midi_to(self):
        lanes = {cc: [[0, .25], [1, .25], [1, .75]] for cc in ("cc1", "channel_pressure", "cc74")}
        notes = [[60, 100, 0, 2], [62, 100, 1, .5], [65, 100, 2, 1]]
        source = dict(id="keys", notes=notes, midi=[], midi_controllers=lanes,
                      speaker=[[0, True], [.5, False], [2, True]])
        routes = MidiRouting([source], 120, 4, 48000)
        gated, controllers = routes.tap({"track": "keys", "tap": "TrackOut"})
        self.assertEqual([(n[0], n[3]) for n in gated], [(60, .5), (65, 1)])
        self.assertEqual(controllers, {cc: [[0, .25]] for cc in lanes})
        self.assertEqual(routes.post_fx("keys")[1], lanes)
        self.assertEqual([n[3] for n in routes.post_fx("keys")[0]], [2, .5, 1])
