"""Arrangement routing, mixer timing and output ranges at both project rates."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import ConversionError, convert, parse
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
from tests.live_set_xml import envelope, field, read, save, set_value, signal_set
from tests.test_render import render_cli

MIXER = "DeviceChain/Mixer/"
OUTPUT = "DeviceChain/AudioOutputRouting/Target"
STEP_OFFSETS = np.array([-48, -24, 0, 16, 48])


class ArrangementMixer(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "input.als"
        self.tree = signal_set(2)
        self.tracks = self.tree.find("LiveSet/Tracks")
        self.source = self.tracks[0]
        self.wave = self.root / "Signal.wav"
        self.clip = self.source.find(".//AudioClip")

    def bus(self, kind, index):
        track = deepcopy(self.source)
        track.tag = kind + "Track"
        track.set("Id", str(index))
        track.find(".//AudioClip/..").clear()
        if kind == "Audio":
            set_value(track, "DeviceChain/MainSequencer/MonitoringEnum", 0)
        self.tracks.insert(0, track)
        return track

    def nested_groups(self):
        inner, outer = self.bus("Group", 101), self.bus("Group", 102)
        for child, parent in [(self.source, inner), (inner, outer)]:
            set_value(child, OUTPUT, "AudioOut/GroupTrack")
            set_value(child, "TrackGroupId", parent.get("Id"))
        return inner, outer

    def send(self, gain, *, pre=False):
        slot = ET.SubElement(self.tree.find("LiveSet/SendsPre"), "SendPreBool", Id="0", Value=str(pre).lower())
        holder = ET.SubElement(self.source.find(MIXER+"Sends"), "TrackSendHolder", Id="0")
        field(holder, "Send/Manual", gain)
        return slot

    def constant(self, level=.25, rate=48000):
        sf.write(self.wave, np.full((5*rate//4, 2), level), rate, subtype="FLOAT")

    def audio(self, rate, *, stems=None):
        save(self.tree, self.path)
        output = self.root / "out.wav"
        render(parse(self.path), output, rate, stems=stems)
        return sf.read(output, dtype="float32")[0]

    def automate(self, control, initial, *points, track=None):
        track = self.source if track is None else track
        event = {"Speaker": "BoolEvent", "CrossFadeState": "EnumEvent"}.get(control, "FloatEvent")
        path = MIXER + control
        target = track.find(path + "/AutomationTarget")
        track.find(path).remove(target)
        envelope(track, track, path, target.get("Id"), event, [(-63072000, initial), *points])

    def test_crossfader_travel_and_assignment(self):
        live = self.tree.find("LiveSet")
        self.automate("CrossFade", -1, (0, -1), (.5, .5), (2, .5), track=live.find("MainTrack"))
        self.automate("CrossFadeState", 0, (0, 0), (1, 2), (1.5, 1))
        # Live's A and B outputs at +0.5, in saved curve order.
        levels = [(.223238, .791321), (.278848, .846931), (.363508, .931591), (.677282, 1),
                  (.994978, 1), (1, 1), (.141291, 1)]
        for rate in (44100, 48000):
            self.constant(rate=rate)
            for curve, (a, b) in enumerate(levels):
                set_value(live, "CrossfadeCurve", curve)
                audio = self.audio(rate)[:, 0]
                np.testing.assert_allclose(4*audio[[rate//2, 3*rate//4, rate]], [a, b, 1], atol=.0001)
                if curve == 2:
                    self.assertAlmostEqual(4*audio[round(5*rate/24)], 2**-.5, delta=.002)

    def test_solo_group_child_and_return(self):
        set_value(self.tree.find("LiveSet"), "SoloInPlace", True)
        group = self.bus("Group", 101)
        ret = self.bus("Return", 102)
        set_value(self.source, OUTPUT, "AudioOut/GroupTrack")
        set_value(self.source, "TrackGroupId", 101)
        self.send(.5)
        sibling = deepcopy(self.source)
        sibling.set("Id", "103")
        self.tracks.append(sibling)
        self.constant()
        for solo, level in [(group, .75), (ret, .25), (self.source, .375)]:
            for track in self.tracks:
                set_value(track, MIXER+"SoloSink", track is solo)
            np.testing.assert_array_equal(self.audio(48000), level)
        set_value(self.source, MIXER+"Speaker", False)
        set_value(self.tree.find("LiveSet"), "SoloInPlace", False)
        np.testing.assert_array_equal(self.audio(48000), .25)

    def test_solo_distinguishes_audio_to_from_a_monitor_tap(self):
        listener = self.bus("Audio", 101)
        set_value(listener, MIXER+"Volume", .5)
        self.constant(.5)
        for solo, target, source, level in [
            (self.source, "Main", "Track.100/PostFxOut", .5),
            (listener, "Main", "Track.100/PostFxOut", .25),
            (self.source, "Track.101/TrackIn", "None", .25),
        ]:
            for track in self.tracks:
                set_value(track, MIXER+"SoloSink", track is solo)
            set_value(self.source, OUTPUT, "AudioOut/"+target)
            set_value(listener, "DeviceChain/AudioInputRouting/Target", "AudioIn/"+source)
            np.testing.assert_array_equal(self.audio(48000), level)

    def test_solo_preserves_pre_fx_detector(self):
        self.tree = read(FIXTURES / "sets/Arrangement Audio MIDI Holdout.als")
        assets = FIXTURES / "sets/Arrangement Audio Assets"
        (self.root / assets.name).symlink_to(assets.resolve(), target_is_directory=True)
        trigger = self.tree.find("LiveSet/Tracks/AudioTrack")
        utility = read(FIXTURES / "devices/Utility.als").find(".//StereoGain")
        set_value(utility, "Gain", .02)
        trigger.find("DeviceChain/DeviceChain/Devices").append(utility)
        target = ".//Compressor2/SideChain/RoutedInput/Routable/Target"
        ducked = self.tree.find("LiveSet/Tracks/MidiTrack")
        for tap, solo, rms in [("PostFxOut", False, .128263), ("PreFxOut", False, .078308),
                               ("PreFxOut", True, .078300)]:
            set_value(ducked, MIXER+"SoloSink", solo)
            set_value(ducked, target, "AudioIn/Track.100/"+tap)
            for rate in (44100, 48000):
                audio = self.audio(rate)[:5*rate//2]
                self.assertAlmostEqual(np.sqrt(np.mean(audio**2)), rms, delta=.00001)

    def test_native_rate_unity_and_sum_through_nested_groups(self):
        self.nested_groups()
        for rate in (44100, 48000):
            x = np.random.default_rng(127).uniform(-.375, .375, (5*rate//4, 2)).astype("float32")
            sf.write(self.wave, x, rate, subtype="FLOAT")
            np.testing.assert_array_equal(self.audio(rate), x)
            second = deepcopy(self.source)
            second.set("Id", "103")
            self.tracks.append(second)
            np.testing.assert_array_equal(self.audio(rate), x + x)
            self.tracks.remove(second)

    def test_monitoring_and_output_are_independent_and_cycles_fail(self):
        receiver = self.bus("Audio", 101)
        self.constant()
        set_value(self.source, MIXER+"Volume", .5)
        set_value(self.source, OUTPUT, "AudioOut/Track.101/TrackIn")
        for tap, level in [("PreFxOut", .375), ("PostFxOut", .375), ("TrackOut", .25)]:
            set_value(receiver, "DeviceChain/AudioInputRouting/Target", "AudioIn/Track.100/"+tap)
            np.testing.assert_array_equal(self.audio(48000), level)
        set_value(receiver, MIXER+"Speaker", False)
        np.testing.assert_array_equal(self.audio(48000), 0)
        set_value(receiver, MIXER+"Speaker", True)
        set_value(receiver, "DeviceChain/MainSequencer/MonitoringEnum", 2)
        with self.assertRaisesRegex(ConversionError, "requires input monitoring"):
            self.audio(48000)
        set_value(receiver, "DeviceChain/MainSequencer/MonitoringEnum", 0)
        set_value(receiver, OUTPUT, "AudioOut/Track.101/TrackIn")
        with self.assertRaisesRegex(ConversionError, "audio routing cycle"):
            self.audio(48000)

    def test_pre_fader_activator_and_signed_delay(self):
        ret = self.bus("Return", 104)
        self.send(1, pre=True)
        set_value(self.source, MIXER+"Volume", 0)
        set_value(self.source, OUTPUT, "AudioOut/None")
        self.automate("Speaker", True, (1, False), (1.5, True))
        for rate in (44100, 48000):
            self.constant(rate=rate)
            for delay, samples, shift in [(10, False, rate//100), (-13, True, -13)]:
                set_value(ret, "TrackDelay/Value", delay)
                set_value(ret, "TrackDelay/IsValueSampleBased", samples)
                y = self.audio(rate)
                self.assertEqual(len(y), 5*rate//4 + max(0, shift))
                self.assertEqual(np.argmax(y[:, 0] > 0), max(0, shift))
                off = int(np.ceil(5*rate/8)) + shift
                np.testing.assert_allclose(y[off:off+76, 0], .25*(1-np.arange(76)/75), atol=3e-7)
                self.assertEqual(y[5*rate//4 + shift - 1, 0], .25)
                np.testing.assert_array_equal(y[5*rate//4 + shift:], 0)

    def test_group_sends_follow_the_output_path(self):
        self.bus("Return", 103)
        inner, outer = self.nested_groups()
        for group in (inner, outer):
            set_value(group, MIXER+"Volume", .5)
        set_value(inner, MIXER+"Pan", 1)
        slot = self.send(.5)
        for rate in (44100, 48000):
            self.constant(rate=rate)
            set_value(outer, MIXER+"Speaker", True)
            slot.set("Value", "false")
            post = self.audio(rate)
            slot.set("Value", "true")
            pre = self.audio(rate)
            np.testing.assert_allclose(post, 1.5*(pre-.125), atol=1e-7)
            self.assertAlmostEqual(float(post[100, 1]), .25*.25*1.5*np.sqrt(2), places=5)
            set_value(outer, MIXER+"Speaker", False)
            np.testing.assert_array_equal(self.audio(rate), 0)

    def test_send_step_follows_pre_fader_tap(self):
        self.bus("Return", 104)
        self.send(.25, pre=True)
        envelope(self.source, self.source, MIXER+"Sends/TrackSendHolder/Send", 8401,
                 "FloatEvent", [(-63072000, .25), (0, .25), (.8, .25), (.8, 1)])
        set_value(self.source, MIXER+"Volume", 0)
        # The send updates one sample later and has its own gain taper.
        for rate, expected in [(44100, [.288284, .360144, .498463, .626907, .864763]),
                               (48000, [.295431, .365644, .493463, .610658, .834663])]:
            self.constant(.125, rate)
            samples = rate//2 + STEP_OFFSETS
            np.testing.assert_allclose(self.audio(rate)[samples, 1]*8, expected, atol=.0003)

    def test_fader_step_precedes_track_delay(self):
        self.automate("Volume", .25, (0, .25), (.8, .25), (.8, 1))
        set_value(self.source, "TrackDelay/Value", 10)
        # Live's individual export tap precedes its own track offset.
        for rate, expected in [(44100, [.290626, .364723, .506441, .634925, .870509]),
                               (48000, [.297347, .369271, .500001, .618088, .841048])]:
            self.constant(.125, rate)
            taps = self.root / "taps"
            mix = self.audio(rate, stems=taps)
            track = sf.read(taps / "AudioTrack100.wav")[0]
            samples = rate//2 + STEP_OFFSETS
            np.testing.assert_allclose(track[samples, 0]*8, expected, atol=.0003)
            np.testing.assert_array_equal(mix[rate//100:], track[:-rate//100])

    def split_pan(self, initial, *points):
        set_value(self.source, MIXER+"PanMode", 1)
        self.automate("SplitStereoPanL", initial, (0, initial), *points)
        self.constant([.25, 0])

    def test_pan_step_matches_live_on_both_sides_of_the_knot(self):
        self.split_pan(-.8, (.5, -.8), (.5, .35), (1.01, .35), (1.01, -.1))
        for rate, expected in [
            (44100, [.2422304, .2307623, .2053923, .1818980, .1422439, .1591756]),
            (48000, [.2409440, .2291698, .2051004, .1834881, .1459517, .1592722]),
        ]:
            y = self.audio(rate)
            indices = int(.3125*rate) + STEP_OFFSETS
            indices = np.append(indices, int(1.01 * .625 * rate))
            np.testing.assert_allclose(y[indices, 0], expected, atol=3e-7)

    def test_stereo_pan_ramp_and_fast_reversals(self):
        self.automate("Pan", -.75, (0, -.75), (1, .92), (1.5, -.8), (2, .8), (2.5, -.8))
        set_value(self.clip, "CurrentEnd", 2.5)
        sf.write(self.wave, np.full((96000, 2), .25), 48000, subtype="FLOAT")
        for rate, expected in [
            (44100, [.0702151, .0822623, .3527873, .2551312, .3004960]),
            (48000, [.0700815, .0810727, .3527832, .2552167, .3004351]),
        ]:
            y = self.audio(rate)
            indices = [96, 800, int(rate*.625), int(rate*1.1), int(rate*1.35)]
            np.testing.assert_allclose(y[indices, 1], expected, atol=2e-5)

    def test_fast_split_pan_gain_interpolation(self):
        self.split_pan(-.7, (.074, .8), (.28, -1), (.52, .99), (.72, -.9))
        for rate, expected in [(44100, [.24295081, .20914726, .16106284, .04469706, .24996528]),
                               (48000, [.24296284, .21342504, .17143488, .04531972, .24996608])]:
            y = self.audio(rate)
            indices = [0, 580, 1087, round(.074*.625*rate), round(.28*.625*rate)]
            np.testing.assert_allclose(y[indices, 0], expected, atol=1e-5)

    def test_fractional_trim_and_resampling_against_live(self):
        self.clip.set("Time", "1")
        set_value(self.clip, "CurrentStart", 1)
        set_value(self.clip, "Loop/LoopStart", .0179537)
        # First four frames of the trimmed noise channel, including the
        # half-frame start at 44.1 kHz and a fresh decimator at 96 kHz.
        for source, rate, expected in [
            (44100, 44100, [.0079483, -.1440420, -.0117115, -.1281526]),
            (44100, 48000, [.0857824, -.1417576, -.0533744, -.0670297]),
            (48000, 44100, [.2625366, .0168352, .0798493, -.0868395]),
            (96000, 48000, [.0004702, .0137950, .0454834, .0572297]),
        ]:
            x = np.random.default_rng(source).uniform(-.3, .3, (source, 2))
            sf.write(self.wave, x, source, subtype="FLOAT")
            y = self.audio(rate)
            start = int(np.ceil(.625*rate))
            np.testing.assert_array_equal(y[:start], 0)
            np.testing.assert_allclose(y[start:start+4, 1], expected, atol=4e-6)

    def test_moved_split_pan_and_render_range(self):
        for field_name, value in (("PanMode", 1), ("SplitStereoPanL", -.5), ("SplitStereoPanR", .75)):
            set_value(self.source, MIXER+field_name, value)
        self.constant([.25, -.125])
        save(self.tree, self.path)
        convert(self.path, self.root / "original")
        project = (self.root / "original").rename(self.root / "moved")
        self.wave.unlink()
        self.path.unlink()
        for rate in (44100, 48000):
            output, taps, stems = (self.root / x for x in ("out.wav", "taps", str(rate)))
            render_cli(project, output, rate, "--start-beat", ".8", "--end-beat", "1.6",
                       "--stems", taps, "--mix-stems", stems)
            y = sf.read(output)[0]
            self.assertEqual(y.shape, (rate//2, 2))
            # Live 12.4.17, two independently positioned source channels.
            np.testing.assert_allclose(y[rate//4], [.20658359, -.02692730], atol=2e-7)
            for stem in [*taps.glob("*.wav"), *stems.glob("*.wav")]:
                np.testing.assert_array_equal(sf.read(stem)[0], y)

    def test_custom_fade_shapes(self):
        for edge in ("In", "Out"):
            for field_name, value in (("Length", .5), ("CurveSkew", .5), ("CurveSlope", .5)):
                set_value(self.clip, "Fades/Fade"+edge+field_name, value)
        for rate in (44100, 48000):
            sf.write(self.wave, np.ones(rate*5//4), rate, subtype="FLOAT")
            y = self.audio(rate)
            np.testing.assert_allclose(y[[rate//4, -rate//4], 0], [.2341, .9038], atol=.0001)
        set_value(self.clip, "Fades/FadeInLength", .0037)
        set_value(self.clip, "Fades/FadeInCurveSlope", 0)
        y = self.audio(48000)
        np.testing.assert_allclose(.25*y[[8, 32, 80, 128, 160], 0],
                                   [.00062838, .00251353, .0343877, .12711391, .2241296], atol=2e-7)

    def test_short_fade_whole_frame_boundary(self):
        # The nominal 10 ms length lands just below 441 and 480 frames in Live.
        set_value(self.clip, "Fades/FadeInLength", .01)
        for rate, expected in [(44100, [.00224117, .04922539, .13684598, .20145154]),
                               (48000, [.00189892, .04233574, .12069941, .18274888])]:
            sf.write(self.wave, np.full(5*rate//4, .25), rate, subtype="FLOAT")
            y = self.audio(rate)
            np.testing.assert_allclose(y[[19, 125, 234, 316], 0], expected, atol=2e-7)

    def test_shaped_crossfade_uses_incoming_source_before_split(self):
        events = self.source.find(".//AudioClip/..")
        left = events[0]
        right = deepcopy(left)
        events.append(right)
        set_value(left, "CurrentEnd", 1)
        set_value(left, "Fades/FadeOutLength", .5)
        right.set("Time", "1")
        set_value(right, "CurrentStart", 1)
        set_value(right, "Loop/LoopStart", .625)
        set_value(right, "Fades/CrossfadeInState", 1)
        for field_name in ("Skew", "Slope"):
            set_value(right, "Fades/FadeInCurve"+field_name, .5)
        sf.write(self.wave, np.ones(60000), 48000, subtype="FLOAT")
        y = self.audio(48000)
        self.assertAlmostEqual(y[18000, 0], .5 + .2341, places=4)
        self.assertEqual(y[30000, 0], 1)
