import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert
from ableton2dawdreamer.runtime.render import render
from ableton2dawdreamer.runtime.tails import effect_tail
from ableton2dawdreamer.tonal import eq8
from tests.test_effects import impulse, process
from tests import FIXTURES
from tests.audio_compare import render_project_cli
from tests.live_set_xml import read, save, set_value


class ExpandedEQTests(unittest.TestCase):
    def test_adaptive_bell_matches_live_after_gain_scaling(self):
        eq = read(FIXTURES / 'devices/EQ Eight.als').find('.//Eq8')
        set_value(eq, 'AdaptiveQ', True)
        set_value(eq, 'Mode', 0)
        for i in range(8):
            set_value(eq, f'Bands.{i}/ParameterA/IsOn', i == 0)
        for key, value in [('Mode', 3), ('Freq', 1000), ('Q', .3), ('Gain', 6)]:
            set_value(eq, 'Bands.0/ParameterA/' + key, value)
        set_value(eq, 'Scale', 2)
        for precision in (0, 1):
            set_value(eq, 'Precision', precision)
            effect = eq8(eq, 120)
            controls = effect['controls']
            self.assertEqual(controls['adaptive_q'], 1)
            # Q inferred from the poles of Live 12.4.17 impulse responses at 1 kHz.
            for db, measured in ((-1.5, .21353), (3, .3), (6, .59214)):
                source = impulse(48000, seconds=.1)
                actual = process(effect['kind'], source, 48000, **dict(controls, db1=db))
                expected = process(effect['kind'], source, 48000, **dict(controls, db1=db, adaptive_q=0, q1=measured))
                np.testing.assert_allclose(actual, expected, atol=1e-5)
            fixed = dict(effect, controls=dict(controls, adaptive_q=0))
            self.assertGreater(effect_tail(effect, 48000), effect_tail(fixed, 48000))
        set_value(eq, 'Bands.0/ParameterA/Mode', 5)
        self.assertNotIn('adaptive_q', eq8(eq, 120)['controls'])

    def test_oversampling_alignment_in_relocated_project(self):
        root = read(FIXTURES / "devices/EQ Eight.als")
        eq = root.find(".//Eq8")
        set_value(eq, "Precision", 1)
        for i in range(8):
            set_value(eq, f"Bands.{i}/ParameterA/IsOn", False)
        with tempfile.TemporaryDirectory() as tmp:
            root_dir = Path(tmp)
            fixture = root_dir / "source.als"
            save(root, fixture)
            project = root_dir / "project"
            convert(fixture, project)
            moved = project.rename(root_dir / "moved")
            fixture.unlink()
            song = json.loads((moved / "arrangement.json").read_text())
            fx = next(fx for fx in song["tracks"][0]["effects"] if fx["kind"] == "eq8_os")
            for rate in (44100, 48000):
                path = root_dir / "on.wav"
                render_project_cli(moved, path, rate, "--tail", ".2")
                fx["enabled"] = False
                baseline = root_dir / "off.wav"
                render(song, baseline, rate, .2, root=moved)
                np.testing.assert_allclose(sf.read(path)[0], sf.read(baseline)[0], atol=1e-6)
                fx["enabled"] = True
