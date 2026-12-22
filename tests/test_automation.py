"""Saved device envelopes through conversion, specialization and playback."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import automation
from ableton2dawdreamer.runtime.automation import operator_updates, physical_master
from ableton2dawdreamer.runtime.render import render
from ableton2dawdreamer.runtime.tails import effect_tail
from tests.live_set_xml import FIXTURES, envelope, read, set_value, signal_set
from tests.test_device_routing import moved_project
from tests.test_effects import process
from tests.test_render import render_cli


def automate(track, device, path, event, *points):
    node = device.find(path)
    target = node.find("AutomationTarget")
    node.remove(target)
    envelope(track, device, path, target.get("Id"), event, points)


class AutomationTests(unittest.TestCase):
    def test_live_gain_and_width_ramps(self):
        # Live 12.4.17, 120 BPM. Constant input isolates the threshold taper.
        for rate in (44100, 48000):
            signal = np.full((2*rate, 2), .8)
            compression = process("compressor", signal, rate, attack=.1, release=1, ratio=4, wet=1,
                                  lanes={"threshold": [[0, .012], [1, .012], [3, .35]]})
            frames = rate*np.array([6, 8, 10, 12])//10
            np.testing.assert_allclose(compression[frames, 0], [.05578, .12051, .19603, .26859], atol=.0003)
            signal[:, 1] *= -1
            wide = process("utility", signal, rate, lanes={"width": [[0, .25], [1, .25], [3, 1.75]]})
            self.assertAlmostEqual(wide[rate, 0]/.8, .83072, delta=.0002)

    def test_live_physical_master_and_fine_timing(self):
        for rate, start, stride in ((44100, 44032, 200), (48000, 47648, 218)):
            # Analog volume step on a held note starting at beat .25.
            low, high = .02935691, .45238864
            lane = [(0, low), (2, low), (2, high)]
            gain = physical_master("analog", lane, rate, 120, .25)
            moving = np.flatnonzero(np.diff(gain) > 0) + 1
            np.testing.assert_array_equal(moving, np.arange(start, start+4000))
            # Two silent ramps. Live resumes partway through the fade at note-on.
            lane = [(0, low), (.09, low), (.58, high), (1.45, high), (2.42, low)]
            gain = physical_master("analog", lane, rate, 120, 3.65)
            onset = int(3.65*rate/2)
            np.testing.assert_allclose(gain[[onset+480, onset+2000, -1]], [.32, .195, low], atol=.02)
            ticks = operator_updates("opFine0", [[0, 0], [1, 0], [3, 220]], rate, 120)
            np.testing.assert_array_equal(np.diff(ticks[1:5]), [stride]*3)

    def test_live_release_automation_only_delays_overlapping_attacks(self):
        tree = read(FIXTURES/"devices/Operator.als")
        automate(tree.find(".//MidiTrack"), tree.find(".//Operator"), "Operator.0/Envelope/ReleaseTime",
                 "FloatEvent", (-1, 12), (1, 12), (3, 480), (4.75, 480), (7, 12))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        project, song = moved_project(folder, tree)
        song["end"] = 8
        song["tracks"][0].update(effects=[], sends={}, notes=[(69, 100, .25+i, .49) for i in range(8)])
        for rate, delayed in ((44100, 61), (48000, 65)):
            render(song, folder/"out.wav", rate, root=project, tail=0)
            audio = abs(sf.read(folder/"out.wav")[0][:, 0])
            starts = np.rint((.25+np.arange(8))*rate/2).astype(int)
            offsets = [np.argmax(audio[s:s+128] > .01) for s in starts]
            np.testing.assert_allclose(offsets, [17, 17, 17, delayed, delayed, 17, 17, 17], atol=2)

    def test_moving_band_and_device_switch_after_relocation(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tree = signal_set(3)
        track = tree.find(".//AudioTrack")
        eq = read(FIXTURES/"devices/EQ Eight.als").find(".//Eq8")
        track.find("DeviceChain/DeviceChain/Devices")[:] = [eq]
        for i in range(8):
            set_value(eq, f"Bands.{i}/ParameterA/IsOn", False)
        band = "Bands.0/ParameterA/"
        for path, setting in (("AdaptiveQ", False), ("Precision", 1), ("Mode", 0), ("On", False),
                              (band+"Mode", 3), (band+"Freq", 400), (band+"Q", 1)):
            set_value(eq, path, setting)
        automate(track, eq, "On", "BoolEvent", (-1, False), (.5, True), (2.5, False))
        automate(track, eq, band+"IsOn", "BoolEvent", (-1, False), (1, True))
        automate(track, eq, band+"Mode", "EnumEvent", (-1, 3), (2, 4))
        automate(track, eq, band+"Gain", "FloatEvent", (-1, 12), (1.5, 12), (2, 0))
        source = folder/"source"
        source.mkdir()
        signal = .1*np.sin(np.arange(48000*3)*(2*np.pi*400/48000))
        sf.write(source/"Signal.wav", signal, 48000, subtype="FLOAT")
        project, song = moved_project(folder, tree)
        for rate in (44100, 48000):
            out = folder/"audio.wav"
            render_cli(project, out, rate)
            audio = sf.read(out)[0][:, 0]
            beat = rate*60/song["tempo"]

            def level(start):
                x = audio[round(start*beat):round((start+.1)*beat)]
                return 10*np.log10(np.mean(x*x))

            dry = level(.2)
            self.assertAlmostEqual(level(.7), dry, delta=.1)
            self.assertAlmostEqual(level(1.2)-dry, 12, delta=.1)
            self.assertAlmostEqual(level(1.7)-dry, 6, delta=.2)
            self.assertLess(level(2.2)-dry, -35)
            self.assertAlmostEqual(level(2.7), dry, delta=.1)

    def test_linked_delay_shares_divisions_but_preserves_right_offset(self):
        tree = signal_set(4)
        track = tree.find(".//AudioTrack")
        delay = read(Path(__file__).parents[1]/"examples/Four Voices.als").find(".//Delay")
        track.find("DeviceChain/DeviceChain/Devices")[:] = [delay]
        for name, value in dict(DelayLine_SyncL=True, DelayLine_Link=True, DelayLine_SmoothingMode=2,
                                DelayLine_PingPong=False, Filter_On=False, Modulation_AmountTime=0,
                                DryWet=1, Feedback=0).items():
            set_value(delay, name, value)
        automate(track, delay, "DelayLine_SyncedSixteenthL", "EnumEvent", (-1, 0), (1, 1))
        automate(track, delay, "DelayLine_OffsetR", "FloatEvent", (-1, .2), (1, .2), (2, -.2))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/"source").mkdir()
        signal = np.zeros(3*48000)
        signal[[6000, 60000]] = .5
        sf.write(folder/"source/Signal.wav", signal, 48000, subtype="FLOAT")
        project, _ = moved_project(folder, tree)
        out = folder/"echo.wav"
        render_cli(project, out, 48000)
        samples = sf.read(out)[0]
        # At 96 BPM the left delay changes from 7,500 to 15,000 frames.
        first, second = np.split(samples, [48000])
        np.testing.assert_allclose(np.argmax(abs(first), axis=0), [13500, 15000], atol=1)
        np.testing.assert_allclose(np.argmax(abs(second), axis=0), [27000, 24000], atol=1)

    def test_live_jump_delay_at_a_moving_tap_boundary(self):
        # Live echoes this click twice on the left. A right-hand offset update
        # skips the second read exactly at frame 52600.
        audio = np.zeros((60000, 2))
        audio[41040] = .5
        echo = process("delay", audio, 48000, transition=2, wet=1, feedback=0, sync_linked=1,
                       lanes={"sync_division": [[0, 125], [2, 125], [2, 250]],
                              "sync_offset_right": [[0, .2], [1, .2], [3, -.2]]})
        np.testing.assert_array_equal(np.flatnonzero(abs(echo[:, 0]) > .1), [47040, 53040])
        np.testing.assert_array_equal(np.flatnonzero(abs(echo[:, 1]) > .1), [47090])

    def test_operator_stage_units_and_curved_attack(self):
        tree = read(FIXTURES/"devices/Operator.als")
        track, op = tree.find(".//MidiTrack"), tree.find(".//Operator")
        for stage in ("Attack", "Release"):
            automate(track, op, f"Operator.0/Envelope/{stage}Time", "FloatEvent", (-1, 50), (1, 400))
        track.find("AutomationEnvelopes/Envelopes/AutomationEnvelope/Automation/Events/FloatEvent").set(
            "CurveControl1Y", ".9")
        lanes = automation(track)[op]
        self.assertEqual(lanes["opAttack0"], [[0, .05, [.5, .9, .5, .5]], [1, .4]])
        self.assertEqual(lanes["opRelease0"], [[0, .05], [1, .4]])

    def test_operator_automation_survives_voice_specialization(self):
        tree = read(FIXTURES/"devices/Operator.als")
        track, op = tree.find(".//MidiTrack"), tree.find(".//Operator")
        automate(track, op, "Globals/SpreadAmount", "FloatEvent", (-1, 0), (2, 0), (3, 50))
        automate(track, op, "Operator.0/Envelope/ReleaseTime", "FloatEvent", (-1, 1), (3, 500))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder/"source").mkdir()
        project, _ = moved_project(folder, tree)
        for rate in (44100, 48000):
            out = folder/"op.wav"
            render_cli(project, out, rate)
            samples = sf.read(out)[0]
            first = samples[rate//2:3*rate//4]
            second = samples[3*rate//2:7*rate//4]
            np.testing.assert_allclose(first[:, 0], first[:, 1], atol=1e-6)
            self.assertGreater(np.max(np.abs(second[:, 0]-second[:, 1])), .01)
            self.assertGreater(len(samples), 2.2*rate)

    def test_unknown_lane_reports_device_and_parameter(self):
        tree = read(FIXTURES/"devices/Operator.als")
        track, op = tree.find(".//MidiTrack"), tree.find(".//Operator")
        automate(track, op, "Globals/Algorithm", "EnumEvent", (-1, 7), (1, 1))
        with self.assertRaisesRegex(ValueError, "Operator/Globals/Algorithm"):
            automation(track)

    def test_numeric_entries_ramp_and_release_extrema_bound_render(self):
        rate = 48000
        signal = np.ones((rate//2, 2))*.1
        full = process("flanger", signal, rate, wet=1)
        ramp = process("flanger", signal, rate, lanes={"level": [[0, 0], [1, 1]]}, wet=1)
        self.assertGreater(abs(full[-1, 0]), .05)
        np.testing.assert_allclose(ramp[:, 0], full[:, 0]*np.arange(len(full))/len(full), atol=.0001)
        room = dict(kind="reverb", controls=dict(wet=1, predelay=.01, decay=.2))
        short = effect_tail(room, rate)
        room["automation"] = {"decay": [[0, .2], [1, 3]]}
        self.assertGreater(effect_tail(room, rate), short+3)
