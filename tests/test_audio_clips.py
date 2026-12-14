"""Exercise portable Arrangement audio projects against Live exports."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import ConversionError, parse
from tests import FIXTURES
from tests.test_render import convert_cli, render_cli
from tests.test_conversion import read_live_set, write_live_set

SETS = FIXTURES / "sets"
EXPORTS = FIXTURES / "audio"
RATES = (44100, 48000)


def render_project(project, folder, rate, *, tail=0, stems=None):
    output = folder / "mix.wav"
    options = ["--tail", str(tail)]
    if stems is not None:
        options.extend(("--stems", stems))
    render_cli(project, output, rate, *options, cwd=folder)
    return sf.read(output, always_2d=True)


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
    def test_unsupported_beats_and_fade_shapes_identify_clip(self):
        name = "Arrangement Audio Holdout.als"
        for clip_name, field, value in (
            ("Beats loop", "TransientResolution", "3"),
            ("Trimmed chirp", "Fades/FadeInCurveSkew", "1.5"),
        ):
            with self.subTest(field=field), TemporaryDirectory() as temp:
                tree = read_live_set(SETS / name)
                clip = next(c for c in tree.findall(".//AudioClip") if c.find("Name").get("Value") == clip_name)
                clip.find(field).set("Value", value)
                source = Path(temp) / name
                assets = "Arrangement Audio Assets"
                source.with_name(assets).symlink_to(SETS / assets)
                write_live_set(tree, source)
                with self.assertRaisesRegex(ConversionError, f"Audio Clips.*{clip_name}.*{field.split('/')[-1]}"):
                    parse(source)

    def test_relocated_live_audio_holdout_timing_fades_and_warp(self):
        name = "Arrangement Audio Holdout"
        bpm = 96
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "source"
            assets = source / "Arrangement Audio Assets"
            assets.mkdir(parents=True)
            for filename in ("Chirp Holdout.wav", "Hits Holdout.wav", "Sustain Holdout.wav"):
                shutil.copyfile(SETS / assets.name / filename, assets / filename)
            shutil.copyfile(SETS / (name + ".als"), source / "input.als")
            original = folder / "project"
            convert_cli(source / "input.als", original)
            project = original.rename(folder / "moved project")
            shutil.rmtree(source)
            song = json.loads((project / "arrangement.json").read_text())
            self.assertEqual(song["tempo"], bpm)
            self.assertEqual(len(song["tracks"][0]["audio_clips"]), 5)

            for rate in RATES:
                excerpts = EXPORTS / str(rate) / (name + " Excerpts.aif")
                with self.subTest(rate=rate), sf.SoundFile(excerpts) as reference:
                    output, actual_rate = render_project(project, folder, rate, tail=(24 - song["end"]) * 60 / bpm)
                    self.assertEqual((reference.samplerate, actual_rate), (rate, rate))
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
                            self.assertLessEqual(abs(np.argmax(live_peak) - np.argmax(model_peak)), .015 * rate)

                    actual = beat_region(output, rate, bpm, 17.5, 20.5)
                    live = reference.read(len(actual))
                    self.assertEqual(live.shape, actual.shape)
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
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "detector.als"
            time = np.arange(3 * rate) / rate
            signal = .8 * np.sin(2 * np.pi * 110 * time)
            sf.write(folder / "detector.wav", signal, rate, subtype="FLOAT")
            for saved_tap, expected in (("TrackOut", "PostMixerOut"), ("PostFxOut", "PostFxOut")):
                with self.subTest(tap=saved_tap):
                    target.set("Value", f"AudioIn/Track.100/{saved_tap}")
                    write_live_set(tree, source)
                    project = folder / saved_tap
                    convert_cli(source, project, cwd=folder)
                    config = project / "arrangement.json"
                    song = json.loads(config.read_text())
                    tracks = {track["name"]: track for track in song["tracks"]}
                    detector, program = tracks["Audio Trigger"], tracks["Ducked MIDI"]
                    compressor = next(effect for effect in program["effects"] if effect.get("sidechain"))
                    self.assertEqual(compressor["sidechain"], {"track": detector["id"], "tap": expected})
                    stems = folder / "stems"
                    detector_path = stems / (detector["id"] + ".wav")
                    program_path = stems / (program["id"] + ".wav")

                    output, actual_rate = render_project(project, folder, rate, stems=stems)
                    self.assertEqual(actual_rate, rate)
                    self.assertEqual(output.shape[1], 2)
                    self.assertGreater(np.max(abs(sf.read(detector_path)[0])), .01)
                    ducked = sf.read(program_path)[0]
                    detector["level"] = 0
                    config.write_text(json.dumps(song))
                    render_project(project, folder, rate, stems=stems)
                    self.assertEqual(np.count_nonzero(sf.read(detector_path)[0]), 0)
                    muted = sf.read(program_path)[0]
                    compressor["enabled"] = False
                    config.write_text(json.dumps(song))
                    render_project(project, folder, rate, stems=stems)
                    bypassed = sf.read(program_path)[0]
                    self.assertLess(np.linalg.norm(ducked), .85 * np.linalg.norm(bypassed))
                    if expected == "PostFxOut":
                        np.testing.assert_array_equal(muted, ducked)
                    else:
                        np.testing.assert_allclose(muted, bypassed, atol=2e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
