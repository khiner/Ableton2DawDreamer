"""Exercise Resonators import, rendering, and shared mix contributions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.resonators import parse_effect
from ableton2dawdreamer.runtime.render import render
from tests.live_set_xml import envelope, saved_device, set_value, signal_set
from tests.test_device_routing import moved_project
from tests.test_mix_stems import strip
from tests.test_render import render_cli


def resonators(**settings):
    values = dict(On=True, InFilterOn=False, InFilterMode=2, InFilterFreq=500,
                  ResMode=False, ResConst=False, ResDecay=75, ResColor=90,
                  Width=.64, DryWet=1, GlobalGain=0, ResNote=57,
                  ResNoteScaleDegrees=0, UseCurrentScale=False)
    for voice in range(1, 6):
        values.update({f"ResOn{voice}": voice == 1, f"ResGain{voice}": 1, f"ResTune{voice}": 0})
        if voice > 1:
            values.update({f"ResPitch{voice}": 0, f"ResPitchScaleDegrees{voice}": 0})
    return saved_device("Resonator", values | settings, manual=True)


class ResonatorsTests(unittest.TestCase):
    def test_saved_modes_and_voice_controls(self):
        device = resonators(ResNote=43.4, ResMode=True, ResConst=True, InFilterMode=3,
                            ResOn5=True, ResPitch5=-24, ResTune5=33, ResGain5=1.98,
                            UseCurrentScale=True, ResNoteScaleDegrees=-7, ResPitchScaleDegrees5=3)
        controls = parse_effect(device, 120)["controls"]
        self.assertEqual((controls["note"], controls["mode"], controls["constant"], controls["filter_mode"]),
                         (43.4, 1, 1, 3))
        self.assertEqual((controls["on5"], controls["pitch5"], controls["tune5"], controls["gain5"]),
                         (1, -24, 33, 1.98))
        self.assertEqual((controls["use_scale"], controls["note_degree"], controls["pitch_degree5"]),
                         (1, -7, 3))
        set_value(device, "ResPitch5", 25)
        with self.assertRaisesRegex(ValueError, "Resonator/ResPitch5"):
            parse_effect(device, 120)

    def test_relocated_project_automation_and_tailed_mix_stem(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            source = work / "source"
            source.mkdir()
            tree = signal_set(2, Fade=False)
            sample = np.zeros((60000, 2), dtype=np.float32)
            sample[[6000, 42000, 59040], 0] = .5
            sf.write(source / "Signal.wav", sample, 48000, subtype="FLOAT")
            effect = resonators(On=False, ResNote=57, ResConst=True, ResDecay=100)
            tree.find(".//MainTrack/DeviceChain/DeviceChain/Devices").append(effect)
            envelope(tree.find(".//MainTrack"), effect, "On", 3000000, "BoolEvent", [(-63072000, False), (1, True)])
            project, song = moved_project(work, tree)
            self.assertTrue((project / "runtime/resonators.dsp").is_file())
            self.assertEqual(song["main"]["effects"][-1]["automation"]["active"], [[0, 0], [1, 1]])
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    output, stems = work / "mix.wav", work / f"stems-{rate}"
                    render_cli(project, output, rate, "--mix-stems", stems, cwd=work)
                    mix, actual_rate = sf.read(output, dtype="float32")
                    self.assertEqual(actual_rate, rate)
                    end = round(1.25 * rate)
                    self.assertGreater(len(mix), end)
                    self.assertGreater(np.max(abs(mix[end:end + rate // 20])), .001)
                    self.assertLess(np.max(abs(mix[-rate // 50:])), 1e-4)
                    self.assertGreater(np.max(abs(mix[rate // 8 - 2:rate // 8 + 3, 0])), .25)
                    self.assertLess(np.max(abs(mix[:rate // 2, 1])), 1e-6)
                    stem, _ = sf.read(next(stems.glob("*.wav")), dtype="float32")
                    np.testing.assert_allclose(stem, mix, atol=5e-7)

    def test_sparse_scale_and_extreme_tuning_at_the_delay_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for rate in (44100, 48000):
                sample = np.zeros((rate, 2), dtype=np.float32)
                sample[[512, rate * 3 // 4, rate * 19 // 20], 0] = .5
                sf.write(root / "excitation.wav", sample, rate, subtype="FLOAT")
                track = strip("track")
                track["audio_clips"] = [dict(sample="excitation.wav", start=0, end=2, offset=0,
                                             gain=1, loop=False, fade_in=0, fade_out=0)]
                effect = dict(kind="resonators", controls=dict(on2=1, wet=1, decay=100,
                                                               color=0, note=12, pitch2=-24))
                main = strip("Main", effects=[effect])
                song = dict(tempo=120, end=2, tracks=[track], returns=[], main=main)

                def audio():
                    path = root / "render.wav"
                    render(song, path, rate, root=root, tail=.75)
                    return sf.read(path, dtype="float32")[0]

                with self.subTest(rate=rate):
                    effect["tuning"] = dict(first=-12, pitches=[-10000])
                    extreme = audio()
                    self.assertTrue(np.isfinite(extreme).all())
                    self.assertGreater(np.max(abs(extreme[16000:])), 1e-5)
                    np.testing.assert_array_equal(extreme[:15000], 0)
                    effect["tuning"]["pitches"] = [-128]
                    np.testing.assert_array_equal(extreme, audio())

                    del effect["tuning"]
                    effect["controls"].update(use_scale=1, scale_root=3, scale_mask=1,
                                              note_degree=-21, pitch_degree2=-21)
                    effect["automation"] = {"note_degree": [[0, -21], [1.6, -21], [1.7, 0]],
                                            "pitch_degree2": [[0, -21], [1.6, -21], [1.7, 0]]}
                    scaled = audio()
                    self.assertTrue(np.isfinite(scaled).all())
                    np.testing.assert_array_equal(scaled[:rate * 3 // 4], extreme[:rate * 3 // 4])
                    after_change = slice(rate * 19 // 20, rate)
                    self.assertGreater(np.max(abs(scaled[after_change] - extreme[after_change])), 1e-4)

    def test_scale_pitch_modes_and_stereo_width(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            effect = dict(kind="resonators", controls=dict(
                wet=1, color=100, on2=1, use_scale=1, scale_root=5, tune2=25,
                scale_mask=sum(1 << interval for interval in (0, 2, 3, 5, 7, 8, 10)),
                pitch_degree2=2,
            ))
            track = strip("source", effects=[effect])
            song = dict(tempo=120, end=1, tracks=[track], returns=[], main=strip("Main"))
            track["audio_clips"] = [dict(sample="pulse.wav", start=0, end=1, offset=0,
                                         gain=1, loop=False, fade_in=0, fade_out=0)]
            for rate in (44100, 48000):
                sample = np.zeros((rate // 2, 2), dtype=np.float32)
                sample[64, 0] = .5
                sf.write(root / "pulse.wav", sample, rate, subtype="FLOAT")
                period = round(rate / (440 * 2 ** ((56.25 - 69) / 12)))  # A-flat and 25 cents.
                for mode, width in ((0, 1), (1, 0)):
                    with self.subTest(rate=rate, mode=mode):
                        effect["controls"].update(mode=mode, width=width)
                        output = root / "mix.wav"
                        render(song, output, rate, root=root, tail=0)
                        signal, _ = sf.read(output, dtype="float32")
                        first = signal[64 + period - 3:64 + period + 4, 0]
                        repeat = signal[64 + 2*period - 3:64 + 2*period + 5, 0]
                        self.assertGreater(np.max(first), .01)
                        self.assertGreater(repeat[np.argmax(abs(repeat))] * (2*mode - 1), .01)
                        np.testing.assert_array_equal(signal[:, 1], signal[:, 0] if width == 0 else 0)
