"""Exercise shared-bus attribution and the serialized float WAV contract."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import parse
from ableton2dawdreamer.runtime.render import render
from tests.test_render import ROOT, convert_cli, render_cli


RATE = 48000


def strip(key, *, direct=True, level=1, effects=()):
    return dict(id=key, name=key, direct=direct, level=level, pan=0, effects=list(effects), sends={})


def fx(kind, **controls):
    return dict(kind=kind, controls=controls)


class MixStemTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.song = dict(tempo=120, end=0, tracks=[], returns=[], main=strip("Main"))

    def track(self, key, samples, start=0, **settings):
        path = key + ".wav"
        sf.write(self.root / path, samples, RATE, subtype="FLOAT")
        end = start + len(samples)
        track = strip(key, **settings)
        track["audio_clips"] = [dict(sample=str(self.root / path), start=2 * start / RATE, end=2 * end / RATE, offset=0,
                                    gain=1, loop=False, fade_in=0, fade_out=0)]
        self.song["tracks"].append(track)
        return track

    def export(self, tag, *, frames=None, taps=None, groups=None, rate=RATE):
        output, directory = self.root / (tag + ".wav"), self.root / tag
        render(self.song, output, rate, frames=frames, stems=taps,
               mix_stems=directory, stem_groups=groups)
        return self.read_bundle(output, directory, frames, rate)

    def read_bundle(self, output, directory, frames=None, rate=RATE):
        def read(path, count):
            with sf.SoundFile(path) as wave:
                self.assertEqual((wave.format, wave.subtype, wave.samplerate, wave.channels),
                                 ("WAV", "FLOAT", rate, 2), path.name)
                if count is not None:
                    self.assertEqual(wave.frames, count, path.name)
                return wave.read(dtype="float64")

        mix = read(output, frames)
        parts = {path.stem: read(path, len(mix)) for path in directory.iterdir()}
        np.testing.assert_allclose(sum(parts.values()), mix, atol=1e-5, rtol=2e-5)
        return mix, parts

    def test_linear_sends_and_latency_compensation_include_full_tail(self):
        limiter = fx("limiter", ceiling_db=0, lookahead=2)
        a = self.track("a", np.full(512, .125), start=96, effects=[limiter])
        b = self.track("b", np.full(512, .25), start=1000, direct=False)
        a["sends"]["Return"] = .5
        b["sends"]["Return"] = 0
        b["send_automation"] = {"Return": [[0, .5], [1, .5]]}
        delay = fx("delay", seconds=.05, feedback=0, wet=1, transition=2)
        self.song["returns"] = [strip("Return", level=.5, effects=[delay])]
        self.song["main"]["effects"] = [limiter]
        mix, parts = self.export("stems")
        self.assertEqual(set(parts), {"a", "b"})
        self.assertGreaterEqual(len(mix), 1512 + 2400)
        np.testing.assert_array_equal(mix[:96], 0)
        np.testing.assert_allclose(parts["a"][96:608], .125, atol=2e-6)
        np.testing.assert_array_equal(parts["b"][:1000 + 2400], 0)
        np.testing.assert_allclose(parts["a"][96 + 2400:608 + 2400], .03125, atol=2e-6)
        np.testing.assert_allclose(parts["b"][1000 + 2400:1512 + 2400], .0625, atol=2e-6)

    def test_range_keeps_group_history_and_pre_fader_send_contributions(self):
        for key, value in (("a", .75), ("b", .5)):
            self.track(key, np.full(512, value), direct=False)["output"] = "group"
        group = strip("group", effects=[fx("saturator", curve=6)])
        group.update(bus=True, sends={"return": .5}, pre_sends=["return"],
                     speaker=[[0, 1], [.01, 0]], automation={"level": [[0, .5], [.1, 1]]})
        self.song["tracks"].append(group)
        delay = fx("delay", seconds=.05, feedback=0, wet=1, transition=2)
        self.song["returns"] = [strip("return", effects=[delay])]
        mix, parts = self.export("whole", frames=3600)
        output, stems = self.root / "excerpt.wav", self.root / "excerpt"
        render(self.song, output, RATE, start_beat=.1, end_beat=.15, mix_stems=stems)
        excerpt, pieces = self.read_bundle(output, stems, 1200)
        np.testing.assert_array_equal(excerpt, mix[2400:])
        for key in ("a", "b"):
            self.assertGreater(pieces[key][0, 0], .1)
            np.testing.assert_array_equal(pieces[key], parts[key][2400:])
        np.testing.assert_array_equal(excerpt[315:], 0)

    def test_nonlinear_main_marginals_then_grouping(self):
        values = dict(a=.75, b=.7, c=-.6)
        for key, value in values.items():
            self.track(key, np.full(512, value), start=22)
        self.song["main"]["effects"] = [fx("saturator", curve=6)]
        frames = 1103
        baseline = self.root / "baseline.wav"
        before_taps = self.root / "before"
        render(self.song, baseline, RATE, stems=before_taps, frames=frames)
        taps = self.root / "taps"
        mix, parts = self.export("plain", frames=frames, taps=taps)
        np.testing.assert_array_equal(mix, sf.read(baseline)[0])
        self.assertEqual({path.name for path in taps.iterdir()}, {path.name for path in before_taps.iterdir()})
        for path in taps.iterdir():
            np.testing.assert_array_equal(sf.read(path)[0], sf.read(before_taps / path.name)[0])
        for key, value in dict(a=.75, b=.475, c=-.375).items():
            np.testing.assert_allclose(parts[key][22:534], value, atol=1e-6)
            np.testing.assert_array_equal(parts[key][:22], 0)
            np.testing.assert_array_equal(parts[key][534:], 0)
        _, grouped = self.export("grouped", frames=frames, groups={"a": "Two voices", "c": "Two voices"})
        self.assertEqual(set(grouped), {"Two voices", "b"})
        np.testing.assert_allclose(grouped["Two voices"][22:534], .375, atol=2e-7)
        np.testing.assert_array_equal(grouped["b"], parts["b"])

        self.song["returns"] = [strip("Return", effects=self.song["main"]["effects"])]
        self.song["main"]["effects"] = []
        for track in self.song["tracks"]:
            track["direct"] = False
            track["sends"]["Return"] = 1
        from_return, return_parts = self.export("shared-return", frames=frames)
        np.testing.assert_allclose(from_return, mix, atol=2e-7, rtol=0)
        for key in values:
            np.testing.assert_allclose(return_parts[key], parts[key], atol=2e-7, rtol=0)

    def test_fixed_external_detector_and_listen_ownership(self):
        self.track("a", np.full(4096, .1))
        self.track("b", np.full(4096, .2))
        detector_track = self.track("key", np.full(4096, .9), direct=False, level=0)
        detector = dict(track="key", tap="PostFxOut")
        settings = dict(threshold=.1, ratio=20, lookahead_ms=10, wet=.8, gain_db=2)
        for key_mix in (None, .6, 1):
            with self.subTest(key_mix=key_mix):
                compressor = fx("compressor", **settings) if key_mix is None else dict(
                    fx("compressor_sidechain", **settings, detector_mix=key_mix, detector_eq=1, detector_mode=3),
                    sidechain=detector,
                )
                self.song["main"]["effects"] = [compressor]
                mix, parts = self.export(f"compressed-{key_mix}", frames=4103)
                self.assertLess(np.mean(mix[2048:4096]), .2)
                np.testing.assert_allclose(parts["a"] * 2, parts["b"], atol=1e-7)
                np.testing.assert_array_equal(parts["key"], 0)
        listen = fx("auto_filter_sidechain", listen=1, detector_mix=.75)
        listen["sidechain"] = detector
        self.song["main"]["effects"] = [listen]
        _, parts = self.export("listen", frames=4103)
        for key, value in (("a", .025), ("b", .05), ("key", .675)):
            np.testing.assert_allclose(parts[key][:4096], value, atol=1e-6)
        self.song["tracks"][0]["direct"] = self.song["tracks"][1]["direct"] = False
        detector_track["effects"] = [fx("delay", seconds=.05, feedback=0, wet=1, transition=2)]
        mix, parts = self.export("listen-detector-tail")
        np.testing.assert_array_equal(parts["key"], mix)
        np.testing.assert_array_equal(parts["a"], 0)
        self.assertGreaterEqual(len(mix), 4096 + 2400)
        np.testing.assert_allclose(parts["key"][4096:4096 + 2400], .675, atol=1e-6)

    def test_gate_uses_full_program_even_where_tracks_cancel(self):
        self.track("a", np.full(4096, .75))
        self.track("b", np.r_[np.full(2048, -.75), np.full(2048, .25)])
        self.track("key", np.full(4096, .25), direct=False)
        settings = dict(threshold=.3, lookahead_ms=10, attack=.01)
        for effect in (fx("gate", **settings), dict(fx("gate_sidechain", **settings, detector_mix=.5),
                                                   sidechain=dict(track="key", tap="PostFxOut"))):
            with self.subTest(kind=effect["kind"]):
                self.song["main"]["effects"] = [effect]
                mix, parts = self.export(effect["kind"], frames=4096)
                np.testing.assert_array_equal(mix[:2048], 0)
                for stem in parts.values():
                    np.testing.assert_array_equal(stem[:1024], 0)
                # The detector has seen the next loud segment, but the delayed program still cancels.
                np.testing.assert_allclose(parts["a"][1920:2048], .75, atol=2e-6)
                np.testing.assert_allclose(parts["b"][1920:2048], -.75, atol=2e-6)
                np.testing.assert_array_equal(parts["key"], 0)

    def test_shared_eq_stems_reconstruct_nearly_cancelling_tracks(self):
        frames = 2 * RATE
        phase = np.arange(frames) * 2 * np.pi * 53 / RATE
        self.track("a", .65 * np.sin(phase), effects=[fx("utility", level=8)])
        self.track("b", -.65 * np.sin(phase + .001), effects=[fx("utility", level=8)])
        self.song["main"]["effects"] = [fx("channel_eq", hz=120, mid=4)]
        mix, parts = self.export("near-null", frames=frames)
        self.assertGreater(np.max(np.abs(parts["a"])), 1)
        self.assertGreater(np.max(np.abs(parts["b"])), 1)
        np.testing.assert_allclose(parts["a"] + parts["b"], mix, atol=2e-6)

    def test_own_startup_sound_has_routed_owners(self):
        self.track("a", np.zeros(512))
        self.track("b", np.zeros(512))
        self.track("unrouted", np.zeros(512), direct=False)
        self.song["main"]["effects"] = [fx("chorus_ensemble", warmth=1)]
        mix, parts = self.export("startup", frames=1024)
        self.assertGreater(np.max(np.abs(mix)), .001)
        np.testing.assert_array_equal(parts["a"], parts["b"])
        np.testing.assert_array_equal(parts["unrouted"], 0)
        for track in self.song["tracks"]:
            track["direct"] = False
        with self.assertRaisesRegex(ValueError, "zero-input audio has no routed track owner"):
            self.export("no-owner", frames=1024)
        self.assertFalse((self.root / "no-owner").exists())

    def test_stock_audio_effects_on_a_shared_return(self):
        t = np.arange(1000) / RATE
        a = self.track("a", .82 * np.sin(2 * np.pi * 1200 * t), start=64)
        b = self.track("b", .51 * np.sin(2 * np.pi * 463 * t), start=152, direct=False)
        a["sends"]["Return"] = .9
        b["sends"]["Return"] = .8
        self.song["tracks"].append(dict(strip("midi", direct=False), notes=[[67, 95, .001, .08]], midi=[]))
        detector = dict(track="a", tap="PostMixerOut")
        cases = [
            fx("utility", bass_mono=1, dc_filter=1), fx("eq8", mode1=3, db1=7), fx("eq8_os", mode1=1),
            fx("eq_three", steep=1, low=1.1), fx("channel_eq", high=1.1),
            fx("auto_pan", pause_in_silence=1, waveform=8), fx("auto_filter", circuit=3, drive=.25),
            dict(fx("auto_filter_sidechain", clip=1, env=.2), sidechain=detector),
            dict(fx("delay", seconds=.013, time_amount=.5, waveform=6), automation={"wet": [[0, .3], [.12, .75]]}),
            dict(fx("filter_delay", milliseconds=18), automation={"milliseconds": [[0, 18], [.12, 26]]}),
            fx("filter_delay_multi"), fx("chorus_ensemble", restart_on_signal=1, warmth=.3, feedback=.3),
            fx("flanger", env_amount=.3, warmth=.3), fx("shifter", mode=2, drive_on=1, drive_db=6),
            dict(fx("shifter_midi", mode=1), midi_source=dict(track="midi", tap="PostFxOut", glide=0, bend_range=2)),
            fx("reverb", freeze=1, mod_depth=2, spin_depth=20), fx("compressor", lookahead_ms=1),
            dict(fx("compressor_sidechain", detector_mix=.6), sidechain=detector), fx("gate", lookahead_ms=1),
            dict(fx("gate_sidechain"), sidechain=detector), fx("limiter", mode=2),
            fx("redux", bits=3, shift=1, jitter=.4), fx("saturator", hq=1, drive_db=9), fx("overdrive"),
        ]
        for effect in cases:
            kind = effect["kind"]
            with self.subTest(kind=kind):
                self.song["returns"] = [strip("Return", effects=[effect])]
                _, parts = self.export(kind, frames=3601)
                self.assertEqual(set(parts), {"a", "b", "midi"})
                np.testing.assert_array_equal(parts["midi"], 0)
                self.assertGreater(np.max(np.abs(parts["a"])), .3)

    def test_cli_geometry_and_group_names(self):
        project = self.root / "converted"
        convert_cli(ROOT / "examples" / "Sine Send.als", project)
        track_ids = [track["id"] for track in json.loads((project / "arrangement.json").read_text())["tracks"]]
        groups = self.root / "roles.json"
        groups.write_text(json.dumps(dict.fromkeys(track_ids, "Both Sines")))
        output, directory = self.root / "result.wav", self.root / "stems"
        render_cli(project, output, 44100, "--frames", "44107", "--mix-stems", directory, "--stem-groups", groups)
        _, parts = self.read_bundle(output, directory, 44107, 44100)
        self.assertEqual(set(parts), {"Both Sines"})

    def test_explicit_frames_bound_sustained_note_echo_from_beat_zero(self):
        self.song = parse(ROOT / "examples" / "Sine Send.als")
        track = self.song["tracks"][0]
        self.song.update(tracks=[track], end=.5, returns=[])
        track["notes"] = [[60, 100, .1, .05]]
        track["midi"] = [dict(type="note_echo", mute=True, pitch=0, delay_gain=1, feedback=1, milliseconds=100)]
        frames = RATE + 1
        mix, _ = self.export("bounded", frames=frames)
        self.assertFalse(mix[:int(.14 * RATE)].any())
        self.assertGreater(np.max(np.abs(mix[int(.8 * RATE):])), .01)
        other = self.root / "bounded-with-tail.wav"
        render(self.song, other, RATE, tail=frames / RATE - .25, frames=frames)
        np.testing.assert_array_equal(sf.read(other)[0], mix)

    def test_rejects_invalid_geometry_groups_or_reused_directories(self):
        self.track("a", np.zeros(512))
        self.track("b", np.zeros(512))
        output, directory = self.root / "mix.wav", self.root / "stems"
        for frames in (True, 1.5, 0, -3):
            with self.subTest(frames=frames), self.assertRaisesRegex(ValueError, "positive integer"):
                render(self.song, output, RATE, frames=frames)
        for groups in ({"Return": "Voice"}, {"a": "../escape"}, {"a": "VOICE", "b": "voice"}, []):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                render(self.song, output, RATE, mix_stems=directory, stem_groups=groups)
        with self.assertRaisesRegex(ValueError, "require a mix-stem directory"):
            render(self.song, output, RATE, stem_groups={})
        with self.assertRaisesRegex(ValueError, "separate"):
            render(self.song, output, RATE, mix_stems=directory, stems=directory)
        directory.mkdir()
        keep = directory / "existing.wav"
        keep.write_text("unchanged")
        with self.assertRaisesRegex(ValueError, "new or empty"):
            render(self.song, output, RATE, mix_stems=directory)
        self.assertEqual(keep.read_text(), "unchanged")
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
