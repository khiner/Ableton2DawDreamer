import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
from tests.audio_compare import render_project_cli
from tests.live_set_xml import read, save, set_value


class ExpandedEQTests(unittest.TestCase):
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
