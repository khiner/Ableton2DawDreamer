"""Exercise compressed audio through the relocated standalone renderer."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import convert
from tests import FIXTURES
from tests.live_set_xml import read, save, set_value
from tests.test_render import render_cli


class SampleFormatTests(unittest.TestCase):
    def test_relocated_projects_keep_and_render_flac_and_ogg(self):
        sets = FIXTURES / "sets"
        bank = sets / "Arrangement Audio Assets"
        audio, rate = sf.read(bank / "Chirp Holdout.wav")
        for suffix in (".flac", ".ogg"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as work:
                folder = Path(work)
                (folder / bank.name).symlink_to(bank, target_is_directory=True)
                live = read(sets / "Arrangement Audio Holdout.als")
                clip = next(c for c in live.iter("AudioClip") if c.find("Name").get("Value") == "Trimmed chirp")
                sample = folder / ("tone" + suffix)
                sf.write(sample, audio, rate)
                set_value(clip, "SampleRef/FileRef/RelativePath", sample.name)
                set_value(clip, "SampleRef/FileRef/Path", "")
                source, project, mix = (folder / name for name in ("input.als", "project", "mix.wav"))
                save(live, source)
                convert(source, project)
                song = json.loads((project / "arrangement.json").read_text())
                (bound,) = (project / c["sample"] for c in song["tracks"][0]["audio_clips"]
                            if c["sample"].endswith(suffix))
                self.assertEqual(bound.read_bytes(), sample.read_bytes())
                sample.unlink()
                render_cli(project, mix, 48000)
                mixed, _ = sf.read(mix)
                self.assertTrue(np.isfinite(mixed).all())
                self.assertGreater(np.max(np.abs(mixed[24000:72000])), .01)
