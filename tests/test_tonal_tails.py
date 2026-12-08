"""Compare automatic tonal ring-out to an explicitly extended stereo render."""

import tempfile
import unittest
from pathlib import Path

import dawdreamer as daw
import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import parse
from ableton2dawdreamer.runtime.render import render
from ableton2dawdreamer.runtime import tails
from ableton2dawdreamer.runtime.tails import effect_tail

ROOT = Path(__file__).resolve().parent.parent


def fx(kind, **controls):
    return {"kind": kind, "controls": controls}


class TonalTailTests(unittest.TestCase):
    def test_filter_curves(self):
        # Include every knot and the values between knots on the knob axis.
        for name, points in (("shelfQ", tails._SHELF_Q), ("steepScale", tails._STEEP_Q),
                             ("autoQ", tails._AUTO_Q)):
            with self.subTest(curve=name):
                knots = [x for x, _ in points]
                x = np.sort(np.r_[knots, np.linspace(knots[0], knots[-1], 513)]).astype("float32")
                expected = [tails._auto_q(v) if name == "autoQ" else tails._eq_damping(v, points)
                            for v in x]
                engine = daw.RenderEngine(48000, 64)
                src = engine.make_playback_processor("input", np.stack([x, x]))
                dsp = engine.make_faust_processor("curve")
                dsp.compile_flags = [*dsp.compile_flags, "-I", str(ROOT / "ableton2dawdreamer" / "runtime")]
                dsp.set_dsp_string(f'c = library("filter_curves.lib"); process = c.{name},c.{name};')
                engine.load_graph([(src, []), (dsp, ["input"])])
                engine.render(len(x) / 48000)
                np.testing.assert_allclose(engine.get_audio()[0], expected, rtol=2e-6)

    def compare_extended(self, rate, inserts, returns=(), master=(), pitch=33):
        song = parse(ROOT / "examples/Sine Send.als")
        song["end"] = 0.5
        track = song["tracks"][0]
        song["tracks"] = [track]
        track["notes"] = [(pitch, 127, 0, 0.5)]
        track["instrument"]["controls"].update(release=0, attack=0, level=1)
        track["effects"] = inserts
        track["direct"] = not returns
        bus = song["returns"][0]
        bus["effects"] = returns
        if not returns:
            track["sends"] = {}
            song["returns"] = []
        song["main"]["effects"] = master
        seconds = sum(effect_tail(e, rate) for e in [*inserts, *returns, *master])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "render.wav"
            render(song, path, rate)
            auto, _ = sf.read(path)
            render(song, path, rate, tail=seconds + 1)
            extended, _ = sf.read(path)
        self.assertAlmostEqual(len(auto) / rate, 0.25 + seconds, delta=1 / rate)
        np.testing.assert_allclose(auto, extended[: len(auto)], atol=2e-6)
        peak = abs(extended).max()
        self.assertGreater(peak, 0.001)
        self.assertLess(abs(extended[len(auto) :]).max(), peak * 1e-4)
        return abs(extended[rate // 4 :]).max()

    def test_audited_bell_and_cascades(self):
        bell = fx("eq8", mode1=3, hz1=55, q1=16, db1=15)
        for rate in (44100, 48000):
            self.assertGreater(self.compare_extended(rate, [bell]), 0.5)
            self.compare_extended(
                rate,
                [bell],
                [fx("auto_filter", hz=55, resonance=0.9)],
                [fx("eq8", mode1=2, hz1=55, q1=1, db1=-6, mode2=6, hz2=120, q2=4)],
            )
