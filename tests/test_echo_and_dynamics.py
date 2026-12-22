"""Timing, gain and routing checks for the three Live effects."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.audio_effects import parse_effect
from ableton2dawdreamer.runtime.render import echo_start, render
from ableton2dawdreamer.runtime.tails import effect_tail
from tests.live_set_xml import envelope, insert, saved_device, signal_set
from tests.test_device_routing import audio_track, moved_project
from tests.test_mix_stems import strip
from tests.test_effects import RATES, process
from tests.test_render import render_cli


GRAIN = dict(On=True, Spray=0, Freq=10, Pitch=0, RandomPitch=0, Feedback=0, NewDryWet=1,
             SyncMode=False, BeatDelayEnum=2, BarDelayOffset=0, MsDelay=80)
ECHO = dict(On=True, Delay_TimeLink=False, Delay_Repitch=True, Delay_RepitchSmoothingTime=.4,
            Feedback=.35, FeedbackInvert=False, ChannelMode=1, InputGain=0, OutputGain=1,
            Clipper_Dry=False, Gate_On=False, Gate_Threshold=-30, Gate_Release=.05,
            Ducking_On=False, Ducking_Threshold=-30, Ducking_Release=.1, Filter_On=False,
            Filter_HighPassFrequency=200, Filter_HighPassResonance=0,
            Filter_LowPassFrequency=2500, Filter_LowPassResonance=0, Modulation_Waveform=0,
            Modulation_Frequency=1, Modulation_Sync=False, Modulation_SyncedRate=12,
            Modulation_PhaseOffset=180, Modulation_EnvelopeMix=0, Modulation_AmountDelay=0,
            Modulation_AmountFilter=0, Modulation_AmountDelayTimesFour=False, Reverb_Level=0,
            Reverb_Decay=.25, Reverb_Location=1, Noise_On=False, Noise_Amount=.5, Noise_Type=.5,
            Wobble_On=False, Wobble_Amount=0, Wobble_Type=0, StereoWidth=1, DryWet=1, DryWetMode=0)
for side, seconds in zip("LR", (.125, .19)):
    ECHO.update({"Delay_" + key + side: value for key, value in dict(
        Sync=False, Time=seconds, SyncedDivision=-3, SyncedSixteenth=3, SyncMode=0, Offset=0).items()})

BANDS = dict(On=True, SplitLowMid=200, SplitMidHigh=2000, SplitLowMidOn=True, SplitMidHighOn=True,
             SoftKnee=False, EnvelopeIsPeak=True, OutputGain=0, GlobalAmount=1, GlobalTime=1,
             SideListen=False, **{"SideChain/OnOff": False, "SideChain/DryWet": 1,
                                  "SideChain/RoutedInput/Volume": 1,
                                  "SideChain/RoutedInput/Routable/Target": "AudioIn/None"})
for band in ("Low", "Mid", "High"):
    BANDS.update({key + band: value for key, value in dict(
        Active=True, Solo=False, InputGain=0, Gain=0, AboveThreshold=-40, BelowThreshold=-60,
        AboveRatio=0, BelowRatio=0, Attack=10, Release=50).items()})


def grain_readout(rate, seconds, scale=1, **controls):
    """A stereo ramp makes the left grain's source position observable in seconds."""
    t = np.arange(seconds*rate)/rate
    return process("grain_delay", np.column_stack((t, t))/scale, rate, **controls)[:, 0]*scale


class EchoAndDynamicsTests(unittest.TestCase):
    def test_grains_and_cross_feedback(self):
        for rate in RATES:
            x = np.zeros((rate, 2))
            x[rate//100] = (.4, .2)
            settings = parse_effect(saved_device("GrainDelay", GRAIN), 120)["controls"]
            y = process("grain_delay", x, rate, **(settings | dict(wet=.25)))
            np.testing.assert_allclose(y[[rate//100, 9*rate//100], 0], [.341421, .058579], atol=2e-5)
            y = process("grain_delay", x, rate, **(settings | dict(feedback=.5)))
            i = round(.17*rate)
            np.testing.assert_allclose(y[i-1:i+3].sum(axis=0), [.1, .2], atol=.001, rtol=0)
            y = process("grain_delay", x, rate, **(settings | dict(pitch=-12)))
            # The stereo grains are staggered by one quarter of the 100 ms window.
            np.testing.assert_allclose(np.argmax(abs(y), axis=0), np.array([.080, .105])*rate, atol=2)
            y = process("grain_delay", x, rate, **(settings | dict(sync=1, offset=.25)))
            self.assertAlmostEqual(np.argmax(abs(y[:, 0]))/rate, .01+.375*1.25, delta=1/rate)

    def test_grain_clock(self):
        # Live read positions on a ramp, in frames from the clip's first sample.
        for rate, expected in [(44100, [27561.99, 49611.79, 71661.58]),
                               (48000, [30000.25, 54000.55, 78000.85])]:
            position = grain_readout(rate, 2, frequency_hz=1, pitch=5.25, sync=1, beat_seconds=.5)
            np.testing.assert_allclose(position[3*rate//4::rate//2]*rate, expected, atol=.05)

    def test_grain_automation(self):
        # Read distances in frames from Live during free-time and frequency sweeps.
        for rate, times, frequencies in [
            (44100, [1515.27, 1427.45, 2191.49, 3542.92], [5331.18, 5268.06, 5350.83, 5567.59]),
            (48000, [1646.95, 1551.52, 2385.03, 3847.28], [5802.60, 5734.10, 5822.62, 6060.13]),
        ]:
            frames = np.rint(np.array([1.374, 1.38, 1.628, 2.087])*rate).astype(int)
            for key, start, end, expected in [("milliseconds", 30, 110, times), ("frequency_hz", 4, 30, frequencies)]:
                position = grain_readout(rate, 3, scale=6, pitch=6, frequency_hz=8, sync=int(key == "frequency_hz"),
                                         beat_seconds=.5, lanes={key: [[0, start], [2.5, start], [4.875, end]]})
                np.testing.assert_allclose((frames/rate-position[frames])*rate, expected, atol=.05)

    def test_grain_randomization(self):
        for rate in RATES:
            centers = np.arange(rate, 6*rate, rate//20)
            delay = centers/rate - grain_readout(rate, 6, spray_ms=200)[centers]
            self.assertGreaterEqual(delay.min(), .079)
            self.assertLessEqual(delay.max(), .281)
            self.assertAlmostEqual(delay.mean(), .18, delta=.015)
            y = grain_readout(rate, 6, pitch=-12, random_pitch=161.2)
            k = round(rate*.00025)
            speed = (y[centers+k]-y[centers-k])*rate/(2*k)
            self.assertAlmostEqual(speed.mean(), .5, delta=.025)
            self.assertAlmostEqual(speed.std(), .1612/np.sqrt(3), delta=.015)

    def test_band_phase_and_external_key(self):
        for rate in RATES:
            x = np.zeros((rate, 2))
            x[0] = 1
            effect = parse_effect(saved_device("MultibandDynamics", BANDS | dict(SoloLow=True)), 120)
            low = process(effect["kind"], x, rate, **effect["controls"])
            response = abs(np.fft.rfft(low[:, 0]))
            np.testing.assert_allclose(response[[100, 200, 400]], [16/17, .5, 1/17], atol=.001)
            settings = BANDS | dict(SplitLowMidOn=False, SplitMidHighOn=False, AboveRatioMid=-.75)
            attack = settings | dict(AboveThresholdMid=-48, AttackMid=100, ReleaseMid=100)
            effect = parse_effect(saved_device("MultibandDynamics", attack), 120)
            y = process(effect["kind"], np.full_like(x, .2), rate, **effect["controls"])
            np.testing.assert_allclose(y[:5, 0], [0, .0024, .024, .084, .121], atol=.002)
            settings["SideChain/RoutedInput/Routable/Target"] = "AudioIn/Track.7/TrackOut"
            lane = {"detector_external": [[0, 0], [1, 1]]}
            keyed = parse_effect(saved_device("MultibandDynamics", settings), 120, automation=lane)
            self.assertEqual(keyed["sidechain"]["tap"], "PostMixerOut")
            y = process(keyed["kind"], x+.005, rate, sidechain=np.full_like(x, .1),
                        lanes=lane, **keyed["controls"])
            self.assertAlmostEqual(y[rate//3, 0], .005, delta=1e-6)
            self.assertAlmostEqual(y[-1, 0], .005*10**(-15/20), delta=1e-6)

    def test_shared_band_gains(self):
        effect = parse_effect(saved_device("MultibandDynamics", BANDS | dict(AboveRatioMid=-.8)), 120)
        for rate in RATES:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                tone = .1*np.sin(2*np.pi*440*np.arange(rate//4)/rate)
                tracks = [audio_track(folder, name, rate, x) for name, x in (("a", 2*tone), ("b", tone))]
                song = dict(tempo=120, end=0, tracks=tracks, returns=[], main=strip("Main", effects=[effect]))
                render(song, folder/"mix.wav", rate, mix_stems=folder/"parts")
                a, b = (sf.read(folder/"parts"/name)[0] for name in ("a.wav", "b.wav"))
                self.assertGreater(np.std(b), .001)
                np.testing.assert_allclose(a, 2*b, atol=2e-6)
                np.testing.assert_allclose(a+b, sf.read(folder/"mix.wav")[0], atol=2e-6)

    def test_echo_motor_start(self):
        # Clock origins recovered from Live's modulated delay after each instrument.
        for rate, block, ramp, preroll in [(44100, 5120, 22016, 4608), (48000, 5632, 24064, 5120)]:
            def start(kind, beat=.25, **automation):
                patch = dict(kind=kind, automation=automation)
                return echo_start([("track", patch, [[60, 100, beat, 1]], 1)], beat, rate, 120)

            for kind in ("analog", "electric", "collision", "drift", "drum_sampler"):
                self.assertEqual(start(kind), block)
            self.assertEqual(start("analog", 1.1, level=[[0, .03], [1, .03], [3, .45]]), ramp)
            # Electric keeps running through a short rest after a volume step.
            step = [[0, .17], [.5, .17], [.5, .67]]
            self.assertEqual(start("electric", 6.58, volume=step), (rate//4)//512*512)
            self.assertEqual(start("electric", 6.6, volume=step), int(3.3*rate)//512*512)
            self.assertEqual(start("simpler"), (rate+7)//8)
            self.assertEqual(start("tension"), -preroll)
            x = np.zeros((rate//2, 2))
            x[rate//8] = .2
            controls = dict(seconds0=.073, wet=1, rate_hz=4, time_amount=.55, wobble=1, wobble_amount=.4)
            y = process("echo", x, rate, preroll_frames=preroll, **controls)
            ref = process("echo", np.pad(x, ((preroll, 0), (0, 0))), rate, **controls)[preroll:]
            self.assertEqual(abs(y[:, 0]).argmax(), abs(ref[:, 0]).argmax())

    def test_echo_resonance(self):
        # Live gains at 350 and 2750 Hz, first quietly and then under drive.
        for rate in RATES:
            t = np.arange(rate)/rate
            level = np.where(t < .4, .01, .6)
            x = level[:, None]*np.sin(2*np.pi*t[:, None]*[350, 2750])
            y = process("echo", x, rate, seconds0=.1, seconds1=.1, wet=1, filter_on=1,
                        highpass_hz=222, lowpass_hz=5381, highpass_res=.3, lowpass_res=.3)
            # Compare corresponding 200 ms windows, compensating the 100 ms delay.
            wet = np.linalg.norm(y.reshape(5, -1, 2), axis=1)[[1, 3]]
            dry = np.linalg.norm(x[rate//10:-rate//10].reshape(4, -1, 2), axis=1)[[0, 2]]
            np.testing.assert_allclose(wet/dry, [[1.565, 1.45], [1.473, 1.332]], atol=.065)

            # Overlapping resonances boost the repeats but must still decay.
            x = .01 * (t < .032) * np.sin(2*np.pi*1700*t)
            y = process("echo", np.column_stack((x, x)), rate, seconds0=.05, wet=1, feedback=.565,
                        filter_on=1, highpass_hz=1200, lowpass_hz=2600, highpass_res=.3, lowpass_res=.21)
            taps = np.linalg.norm(y[:, 0].reshape(20, -1), axis=1)[1:]
            np.testing.assert_allclose(taps[1:] / taps[:-1], .91, atol=.015)

    def test_echo_return_and_tail_guards(self):
        effect = parse_effect(saved_device("Echo", ECHO), 120)
        for key in ("noise", "feedback"):
            with self.assertRaisesRegex(ValueError, "--tail"):
                effect_tail(effect | {"automation": {key: [[0, 1]]}}, 48000)
        for rate in RATES:
            x = np.zeros((rate, 2))
            x[rate//100] = (.4, .2)
            y = process("echo", x, rate, **effect["controls"])
            for channel, t, gain in [(0, .135, .410), (1, .325, .397), (0, .45, .049)]:
                i = round(rate*t)
                self.assertAlmostEqual(y[i-3:i+4, channel].sum(), gain, delta=.01)

    def test_echo_plate_and_modulated_taps(self):
        effect = parse_effect(saved_device("Echo", ECHO | dict(
            ChannelMode=0, Feedback=0, Reverb_Level=1, Reverb_Decay=.2)), 120)
        for rate in RATES:
            x = np.zeros((2*rate, 2))
            x[rate//10, 0] = .5
            y = process("echo", x, rate, **effect["controls"])
            # Post-delay plate. The right reflection of a left impulse
            # arrives before the independent 190 ms right delay would.
            start = round(.235*rate)
            peaks = np.argmax(abs(y[start:start+rate//70]), axis=0)+start
            np.testing.assert_allclose(peaks/rate, [.24394, .24685], atol=2/rate)
            l, r = np.linalg.norm(y[start:], axis=0)
            self.assertAlmostEqual(r/l, .172, delta=.01)
            # A free LFO starts with the clip, even on a shared bus.
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                x.fill(0)
                x[0, 0] = .24
                track = audio_track(folder, "late", rate, x)
                track["audio_clips"][0].update(start=2.5, end=6.5)
                controls = effect["controls"] | dict(reverb=0, time_amount=.5)
                main = strip("Main", effects=[effect | dict(controls=controls)])
                song = dict(tempo=120, end=6.5, tracks=[track], returns=[], main=main)
                render(song, folder/"out.wav", rate, tail=0)
                y, _ = sf.read(folder/"out.wav")
                self.assertAlmostEqual(np.argmax(abs(y[:, 0]))/rate, 1.25+.12142, delta=1/rate)

    def test_linked_echo_keeps_independent_tape_offsets(self):
        # Live stereo ramp samples at three phases of the same wobble cycle.
        for rate in RATES:
            ramp = np.arange(3*rate) / (40*rate)
            y = process("echo", np.column_stack((ramp, ramp)), rate, linked=1, seconds0=.5,
                        offset1=.04125, wobble=1, wobble_amount=.234375, wobble_type=.1875, wet=1)
            frames = np.rint(rate*np.array([1.1, 1.8, 2.68])).astype(int)
            np.testing.assert_allclose(y[frames], [[.01502615, .01451122], [.03250029, .03198554],
                                                  [.05438475, .05386873]], atol=2e-5)

    def test_echo_room_and_slow_wobble_decay(self):
        # Run beyond the delay buffer length to catch a drifting read head.
        for rate in RATES:
            x = np.zeros((7*rate, 2))
            x[0] = 1
            y = process("echo", x, rate, seconds0=.09, seconds1=.12, wet=1, feedback=.5,
                        wobble=1, wobble_amount=.25, wobble_type=.055, filter_on=1,
                        highpass_res=.14, lowpass_res=.2, reverb=.4, decay=.5, location=1)
            self.assertGreater(np.max(abs(y[:rate])), .1)
            self.assertLess(np.max(abs(y[5*rate:])), 1e-6)

    def test_portable_automated_chain(self):
        tree = signal_set(2, Fade=False)
        track = tree.find("LiveSet/Tracks/AudioTrack")
        for i, (tag, settings, key) in enumerate([
                ("MultibandDynamics", BANDS, "GlobalAmount"), ("GrainDelay", GRAIN, "NewDryWet"),
                ("Echo", ECHO, "Feedback")]):
            device = insert(track, tag, settings)
            envelope(track, device, key, 92000+i, "FloatEvent", [(-1, 0), (1, .3)])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "source").mkdir()
            t = np.arange(48000)/48000
            sf.write(folder / "source/Signal.wav", .1*np.sin(2*np.pi*440*t), 48000)
            project, song = moved_project(folder, tree)
            effects = song["tracks"][0]["effects"]
            self.assertEqual([e["kind"] for e in effects], ["multiband", "grain_delay", "echo"])
            self.assertTrue(all(e["automation"] for e in effects))
            for rate in RATES:
                render_cli(project, "mix.wav", rate, cwd=folder)
                y, sr = sf.read(folder / "mix.wav")
                self.assertEqual(sr, rate)
                self.assertGreater(np.std(y[:rate]), .005)
                self.assertLess(np.max(abs(y[-rate//10:])), 1e-5)
