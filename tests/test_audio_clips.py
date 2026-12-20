"""Exercise portable Arrangement audio projects against Live exports."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import ConversionError, parse
from ableton2dawdreamer.runtime.audio_clips import track_audio
from tests import FIXTURES
from tests.live_set_xml import clip_envelope, set_value, signal_set
from tests.test_render import convert_cli, render_cli
from tests.test_conversion import EXAMPLE, read_live_set, write_live_set

SETS = FIXTURES / "sets"
EXPORTS = FIXTURES / "audio"
RATES = (44100, 48000)


def rms(signal):
    return np.sqrt(np.mean(np.square(signal), axis=0))


def beat_region(audio, rate, bpm, begin, end):
    frames_per_beat = rate * 60 / bpm
    return audio[round(begin * frames_per_beat):round(end * frames_per_beat)]


def dominant_frequency(signal, rate):
    size = 8 * len(signal)
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal)), n=size))
    return rate * np.argmax(spectrum) / size


class AudioClipTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "signal.als"

    def settings(self, tree):
        write_live_set(tree, self.source)
        return parse(self.source)["tracks"][0]["audio_clips"][0]

    def render(self, project, rate, *, tail=0, stems=None):
        output = self.root / "mix.wav"
        options = ["--tail", str(tail)]
        if stems is not None:
            options.extend(("--stems", stems))
        render_cli(project, output, rate, *options, cwd=self.root)
        audio, actual_rate = sf.read(output, always_2d=True)
        self.assertEqual(actual_rate, rate)
        self.assertEqual(audio.shape[1], 2)
        return audio

    def render_signal(self, tree, signal):
        sample = self.root / "Signal.wav"
        project = self.root / "project"
        sf.write(sample, signal, 48000, subtype="FLOAT")
        write_live_set(tree, self.source)
        convert_cli(self.source, project)
        sample.unlink()
        for rate in RATES:
            yield rate, self.render(project, rate)[:, 0]

    def test_analysis_is_optional_and_edits_take_precedence(self):
        tree = signal_set(1, IsWarped=True)
        clip = tree.find(".//AudioClip")
        for ext in (".wav", ".wav.asd"):
            shutil.copyfile(EXAMPLE.parent / "Samples" / ("Glass" + ext), self.root / ("Signal" + ext))

        saved = self.settings(tree)
        self.assertEqual(saved["onsets"], [1 / 48000])
        self.assertEqual(saved["snap_points"][-1], .3)
        set_value(clip, "Onsets/HasUserOnsets", True)
        ET.SubElement(clip.find("Onsets/UserOnsets"), "OnsetEvent", Time=".1")
        self.assertEqual(self.settings(tree)["onsets"], [.1])
        (self.root / "Signal.wav.asd").write_bytes(b"incomplete")
        self.assertNotIn("snap_points", self.settings(tree))

    def test_beats_preserve_and_repetition(self):
        # Stretch a rising ramp to twice its duration. The second half of
        # each eighth note reveals which way the repeating head travels.
        sf.write(self.root / "Signal.wav", np.arange(96000) / 96000, 48000, subtype="FLOAT")
        for mode in range(3):
            tree = signal_set(4, IsWarped=True, TransientResolution=3, TransientLoopMode=mode)
            clip = tree.find(".//AudioClip")
            for i, marker in enumerate(clip.find("WarpMarkers")):
                marker.attrib.update(BeatTime=str(i*4), SecTime=str(i*1.25))
            settings = self.settings(tree)
            for rate in RATES:
                y = track_audio([settings], self.root, rate, 96)[0][0]
                part = y[round(.16*rate):round(.19*rate)]
                if mode == 0:
                    self.assertFalse(part.any())
                else:
                    self.assertGreater((1 if mode == 1 else -1) * (part[-1] - part[0]), .014)
                    decay = track_audio([dict(settings, transient_envelope=50)], self.root, rate, 96)[0][0]
                    at = round(.18125*rate)
                    self.assertAlmostEqual(decay[at] / y[at], .775, delta=.003)

    def test_beats_reverse_turns_keep_phase(self):
        # A ramp makes the source frame audible. Four successive reverse
        # passes in Live 12.4.17 at +12 st, Preserve 1/8 and 120 BPM.
        sf.write(self.root / "ramp.wav", .1 + .07*np.arange(48000)/48000, 48000, subtype="FLOAT")
        clip = dict(sample="ramp.wav", start=0, end=.5, gain=1, offset=0, loop=False,
                    fade_in=0, fade_out=0, warp_markers=[[0, 0], [4, 1]], preserve=.5,
                    transpose=12, snap_points=[t/48000 for t in (0, 280, 1565, 2452, 3246, 4442, 5447)])
        for rate, expected in ((44100, [3410.15, 3453.70, 3497.23, 3540.77]),
                               (48000, [3410, 3450, 3490, 3530])):
            def source_frames(settings):
                y = track_audio([settings], self.root, rate, 120)[0][0]
                return (y.astype(float) - .1) * 48000 / .07

            frames = np.rint(rate * np.array([.057, .098, .139, .180])).astype(int)
            np.testing.assert_allclose(source_frames(clip)[frames], expected, atol=.05)

            # Identical slice boundaries, but only the fixed grid
            # requires a complete repeat before the next attack.
            fixed = dict(clip, transpose=0)
            edited = dict(fixed, preserve=None, onsets=[0, .125, .25])
            for settings, frame in ((fixed, 5200), (edited, 3240 if rate == 48000 else 3241.12)):
                self.assertAlmostEqual(source_frames(settings)[round(11200 * rate / 48000)], frame, delta=.05)

            # Seek a quarter beat into a stretched slice. Live resumes
            # at these source frames even when later repeats are gated.
            trimmed = dict(fixed, offset=.25, warp_markers=[[0, .5], [5, 1.75]],
                           snap_points=[n/48000 for n in (23799, 24625, 25465, 26877, 28155, 29427, 30663)])
            for division, gated, forward in ((.5, 24480, 27444), (None, 27480, 28729)):
                for mode, frame in (("off", gated), ("forward", forward)):
                    settings = dict(trimmed, preserve=division, transient_loop=mode, onsets=[.5, .625, .75])
                    self.assertAlmostEqual(source_frames(settings)[8] - 8 * 48000 / rate, frame, delta=.05)

    def test_edited_transients_follow_groove_timing_and_velocity(self):
        tree = signal_set(4, IsWarped=True)
        groove = read_live_set(EXAMPLE).find(".//Grooves/Groove")
        tree.find("LiveSet/GroovePool/Grooves")[:] = [groove]
        set_value(tree.find("LiveSet/MainTrack"), "DeviceChain/Mixer/GlobalGrooveAmount", 100)
        set_value(groove, "VelocityAmount", 100)
        for i, note in enumerate(groove.findall(".//MidiNoteEvent")):
            note.attrib.update(Time=str(i/4 + (.05 if i % 4 == 1 else 0)), Velocity="100")
        clip = tree.find(".//AudioClip")
        set_value(clip, "GrooveSettings/GrooveId", groove.get("Id"))
        set_value(clip, "Onsets/HasUserOnsets", True)
        for i, marker in enumerate(clip.find("WarpMarkers")):
            marker.attrib.update(BeatTime=str(i*4), SecTime=str(i*2.5))
        x = np.zeros(120000)
        for t in (.15625, .78125, 1.40625):
            ET.SubElement(clip.find("Onsets/UserOnsets"), "OnsetEvent", Time=str(t))
            x[round(t*48000)] = .8
        for rate, y in self.render_signal(tree, x):
            for beat in (.30, 1.30, 2.30):
                t = round(beat * 60 / 96 * rate)
                self.assertLessEqual(abs(np.argmax(abs(y[t-100:t+100])) - 100), 1)
            if rate == 48000:
                self.assertAlmostEqual(20*np.log10(y.max() / .8), -70 * 27/127, delta=.01)

    def test_repitch_uses_local_marker_speed(self):
        tree = signal_set(4, IsWarped=True, WarpMode=3, PitchCoarse=7)
        markers = tree.find(".//AudioClip/WarpMarkers")
        markers[:] = []
        for i, (beat, seconds) in enumerate(((0, 0), (1, .3125), (2, 1.25), (4, 2.5))):
            ET.SubElement(markers, "WarpMarker", Id=str(i), BeatTime=str(beat), SecTime=str(seconds))
        signal = .5 * np.sin(2*np.pi*200*np.arange(120000)/48000)
        for rate, y in self.render_signal(tree, signal):
            for beat, hz in enumerate((100, 300, 200)):
                self.assertAlmostEqual(dominant_frequency(beat_region(y, rate, 96, beat+.1, beat+.9), rate),
                                       hz, delta=.5)

    def test_clip_pitch_and_independent_gain_loop(self):
        tree = signal_set(4, IsWarped=True, PitchCoarse=-2, PitchFine=50)
        seq = tree.find(".//AudioTrack/DeviceChain/MainSequencer")
        events = seq.find("Sample/ArrangerAutomation/Events")
        clip = events[0]
        set_value(clip, "Loop/LoopOn", True)
        set_value(clip, "Loop/LoopEnd", 2)
        for i, marker in enumerate(clip.find("WarpMarkers")):
            marker.attrib.update(BeatTime=str(4*i), SecTime=str(2.5*i))

        clip_envelope(clip, seq.find("TranspositionModulationTarget").get("Id"),
                      [(0, 0), (1, 0), (1, 7), (2, 7)])
        gain = clip_envelope(clip, seq.find("VolumeModulationTarget").get("Id"),
                             [(0, 0), (1, 1)], loop=(0, 1, 0))
        gain[0].set("CurveControl1Y", "0")
        plain = deepcopy(clip)
        plain.set("Time", "4")
        for key, val in (("CurrentStart", 4), ("CurrentEnd", 6), ("IsWarped", False), ("Loop/LoopOn", False)):
            set_value(plain, key, val)
        events.append(plain)

        t = np.arange(120000) / 48000
        signal = .3 * np.sin(2*np.pi*440*t) * (t % .625 < .58)
        for rate, y in self.render_signal(tree, signal):
            for beat, pitch in enumerate((-1.5, 5.5, -1.5, 5.5, -1.5, -1.5)):
                tone = beat_region(y, rate, 96, beat+.4, beat+.6)
                self.assertAlmostEqual(dominant_frequency(tone, rate), 440 * 2**(pitch/12), delta=1)
                # Halfway along the cubic the value is .3125. Warp off ignores both lanes.
                self.assertAlmostEqual(20*np.log10(rms(tone)*np.sqrt(2)/.3),
                                       -13.75 if beat < 4 else 0, delta=.6)

    def test_pitched_attacks_follow_warp_markers(self):
        clip = dict(sample="hits.wav", start=0, end=4, fade_in=0, fade_out=0, gain=1,
                    offset=0, loop=False, warp_markers=[[0, 0], [1.5, 1], [4, 2]])
        for rate in RATES:
            t = np.arange(400) / rate
            burst = np.zeros(rate // 2)
            burst[:len(t)] = .7 * np.exp(-600*t) * np.cos(2*np.pi*1000*t)
            sf.write(self.root / "hits.wav", np.tile(burst, 4), rate)
            for pitch in (-12, 12):
                audio, _ = track_audio([dict(clip, transpose=pitch)], self.root, rate, 120)
                for second in (0, .375, .75, 1.375):
                    center = round(second * rate)
                    left = max(0, center - 480)
                    window = abs(audio[0, left:center+480])
                    self.assertLessEqual(abs(left + np.argmax(window) - center), 4)
                    self.assertGreater(window.max(), .6)

            # At 44.1 kHz both the clip start and the local attack
            # fall between frames, but their sum lands on a frame.
            shifted = dict(clip, start=4.5, end=5.8, warp_markers=[[0, 0], [1.4, 1]],
                           onsets=[0, .5, 1, 1.5])
            audio, _ = track_audio([shifted], self.root, rate, 96)
            center = round(5.2 * rate * 60 / 96)
            self.assertEqual(np.argmax(abs(audio[0, center-10:center+10])), 10)

    def test_unsupported_beats_and_fade_shapes_identify_clip(self):
        assets = "Arrangement Audio Assets"
        (self.root / assets).symlink_to(SETS / assets)
        for clip_name, field, value in (
            ("Beats loop", "TransientResolution", "7"),
            ("Trimmed chirp", "Fades/FadeInCurveSkew", "1.5"),
        ):
            with self.subTest(field=field):
                tree = read_live_set(SETS / "Arrangement Audio Holdout.als")
                clip = next(c for c in tree.findall(".//AudioClip") if c.find("Name").get("Value") == clip_name)
                clip.find(field).set("Value", value)
                with self.assertRaisesRegex(ConversionError, f"Audio Clips.*{clip_name}.*{field.split('/')[-1]}"):
                    self.settings(tree)

    def test_relocated_live_audio_holdout_timing_fades_and_warp(self):
        name = "Arrangement Audio Holdout"
        bpm = 96
        source = self.root / "source"
        assets = source / "Arrangement Audio Assets"
        assets.mkdir(parents=True)
        for filename in ("Chirp Holdout.wav", "Hits Holdout.wav", "Sustain Holdout.wav"):
            shutil.copyfile(SETS / assets.name / filename, assets / filename)
        shutil.copyfile(SETS / (name + ".als"), source / "input.als")
        original = self.root / "project"
        convert_cli(source / "input.als", original)
        project = original.rename(self.root / "moved project")
        shutil.rmtree(source)
        song = json.loads((project / "arrangement.json").read_text())
        self.assertEqual(song["tempo"], bpm)
        self.assertEqual(len(song["tracks"][0]["audio_clips"]), 5)

        for rate in RATES:
            excerpts = EXPORTS / str(rate) / (name + " Excerpts.aif")
            with self.subTest(rate=rate), sf.SoundFile(excerpts) as reference:
                output = self.render(project, rate, tail=(24 - song["end"]) * 60 / bpm)
                self.assertEqual(reference.samplerate, rate)
                self.assertEqual(reference.channels, 2)
                self.assertEqual(output.shape, (15 * rate, 2))  # Full Live export shape.
                self.assertTrue(np.isfinite(output).all())
                self.assertLess(np.max(abs(beat_region(output, rate, bpm, 3.9, 4.4))), 1e-6)

                # The Live fixture concatenates these windows in comparison order.
                for bounds in ((.75, 3.75), (5.75, 6.5)):
                    actual = beat_region(output, rate, bpm, *bounds)
                    live = reference.read(len(actual))
                    self.assertEqual(live.shape, actual.shape)
                    np.testing.assert_array_less(rms(actual - live) / rms(live), .001)

                for beat in (9.60, 10.30, 10.92, 12.356, 12.78, 14.10):
                    with self.subTest(transient=beat):
                        center = round(beat * 60 / bpm * rate)
                        radius = round(.075 * rate)
                        window = slice(center - radius, center + radius)
                        actual = output[window]
                        live = reference.read(len(actual))
                        self.assertEqual(live.shape, actual.shape)
                        live_peak = np.max(abs(live), axis=1)
                        model_peak = np.max(abs(actual), axis=1)
                        self.assertGreater(live_peak.max(), .08)
                        self.assertGreater(model_peak.max(), .45 * live_peak.max())
                        self.assertLess(model_peak.max(), 1.5 * live_peak.max())
                        self.assertLessEqual(abs(np.argmax(live_peak) - np.argmax(model_peak)), 4)

                actual = beat_region(output, rate, bpm, 17.5, 20.5)
                live = reference.read(len(actual))
                self.assertEqual(live.shape, actual.shape)
                np.testing.assert_array_less(rms(actual - live) / rms(live), .001)
                for channel in (0, 1):
                    live_pitch = dominant_frequency(live[:, channel], rate)
                    model_pitch = dominant_frequency(actual[:, channel], rate)
                    self.assertAlmostEqual(live_pitch, 467, delta=2)
                    self.assertLess(abs(1200 * np.log2(model_pitch / live_pitch)), 8)
                self.assertEqual(reference.tell(), reference.frames)

    def test_audio_detector_taps_and_midi_stem(self):
        tree = read_live_set(SETS / "Arrangement Audio MIDI Holdout.als")
        events = tree.find(".//AudioTrack/DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
        first, warped = events.findall("AudioClip")
        events.remove(warped)
        first.find("SampleRef/FileRef/RelativePath").set("Value", "detector.wav")
        target = tree.find(".//Compressor2/SideChain/RoutedInput/Routable/Target")
        self.assertTrue(target.get("Value").endswith("/TrackOut"))

        rate = 48000
        time = np.arange(3 * rate) / rate
        signal = .8 * np.sin(2 * np.pi * 110 * time)
        sf.write(self.root / "detector.wav", signal, rate, subtype="FLOAT")
        for saved_tap, expected in (("TrackOut", "PostMixerOut"), ("PostFxOut", "PostFxOut")):
            with self.subTest(tap=saved_tap):
                target.set("Value", f"AudioIn/Track.100/{saved_tap}")
                write_live_set(tree, self.source)
                project = self.root / saved_tap
                convert_cli(self.source, project, cwd=self.root)
                config = project / "arrangement.json"
                song = json.loads(config.read_text())
                tracks = {track["name"]: track for track in song["tracks"]}
                detector, program = tracks["Audio Trigger"], tracks["Ducked MIDI"]
                compressor = next(effect for effect in program["effects"] if effect.get("sidechain"))
                self.assertEqual(compressor["sidechain"], {"track": detector["id"], "tap": expected})
                stems = self.root / "stems"
                detector_path = stems / (detector["id"] + ".wav")
                program_path = stems / (program["id"] + ".wav")

                def render_stems():
                    config.write_text(json.dumps(song))
                    self.render(project, rate, stems=stems)
                    return sf.read(program_path)[0]

                ducked = render_stems()
                self.assertGreater(np.max(abs(sf.read(detector_path)[0])), .01)
                detector["level"] = 0
                muted = render_stems()
                self.assertEqual(np.count_nonzero(sf.read(detector_path)[0]), 0)
                compressor["enabled"] = False
                bypassed = render_stems()
                self.assertLess(np.linalg.norm(ducked), .85 * np.linalg.norm(bypassed))
                if expected == "PostFxOut":
                    np.testing.assert_array_equal(muted, ducked)
                else:
                    np.testing.assert_allclose(muted, bypassed, atol=2e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
