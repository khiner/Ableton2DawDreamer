"""Exercise the converter and generated renderer through their public CLIs."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.convert import parse
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES

ROOT = Path(__file__).resolve().parent.parent


def convert_cli(source, project, *, cwd=None):
    subprocess.run([sys.executable, ROOT / "convert.py", source, project], cwd=cwd, check=True)


def render_audio(song, rate, *, dtype="float64", **options):
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "mix.wav"
        render(song, output, rate, **options)
        return sf.read(output, dtype=dtype)[0]


def note_phases(audio, rate, notes, start, length):
    """Fundamental phase in degrees relative to note-on at 120 BPM."""
    window = np.hanning(round(length*rate))
    phases = []
    for key, _, beat, _ in notes:
        i = round((beat/2+start)*rate) + np.arange(len(window))
        hz = 440*2**((key-69)/12)
        carrier = np.exp(-2j*np.pi*hz*(i/rate-beat/2))
        phases.append(np.angle(audio[i] @ (window*carrier), deg=True))
    return phases


def render_cli(project, output, rate, *options, cwd=None):
    subprocess.run(
        [sys.executable, project / "render.py", output, "--rate", str(rate), *options],
        cwd=cwd, check=True,
    )


class PortableProjectTests(unittest.TestCase):
    def test_other_release_examples_convert_through_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("Sine Send", "Sidebands", "Crosscurrent"):
                with self.subTest(example=name):
                    project = folder / name
                    convert_cli(ROOT / "examples" / (name + ".als"), project, cwd=folder)
                    self.assertTrue((project / "render.py").is_file())
                    self.assertTrue(json.loads((project / "arrangement.json").read_text())["tracks"])

    def test_relocated_release_samples_and_editable_stems(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "source"
            samples = source / "Samples"
            samples.mkdir(parents=True)
            for name in ("Glass.wav", "Glass.wav.asd", "Knock.wav"):
                shutil.copyfile(ROOT / "examples/Samples" / name, samples / name)
            shutil.copyfile(ROOT / "examples/Four Voices.als", source / "song.als")
            original = folder / "original"
            convert_cli(source / "song.als", original, cwd=folder)
            project = original.rename(folder / "relocated project")
            shutil.rmtree(source)

            config = project / "arrangement.json"
            song = json.loads(config.read_text())
            sampled = [track for track in song["tracks"] if "sample" in track["instrument"]]
            self.assertTrue(sampled)
            baseline_level = song["main"]["level"]
            for rate in (44100, 48000):
                with self.subTest(rate=rate):
                    for label, gain in (("base", 1), ("edited", .5)):
                        song["main"]["level"] = baseline_level * gain
                        config.write_text(json.dumps(song))
                        render_cli(project, f"{label}.wav", rate, "--stems", label, cwd=folder)
                    base, actual_rate = sf.read(folder / "base.wav", always_2d=True)
                    self.assertEqual(actual_rate, rate)
                    self.assertEqual(base.shape[1], 2)
                    self.assertTrue(np.isfinite(base).all())
                    self.assertGreater(np.max(abs(base)), .1)
                    np.testing.assert_allclose(sf.read(folder / "edited.wav")[0], base * .5, atol=2e-6)

                    strips = [*song["tracks"], *song["returns"]]
                    for track in strips:
                        filename = track["id"] + ".wav"
                        stem, stem_rate = sf.read(folder / "base" / filename)
                        self.assertEqual(stem_rate, rate)
                        if track in sampled:
                            self.assertGreater(np.max(abs(stem)), .01, track["name"])
                        np.testing.assert_array_equal(sf.read(folder / "edited" / filename)[0], stem)

    def test_live_mixer_fader_and_send_automation(self):
        name = "Mixer Fader and Send"
        rate = 48000
        source = FIXTURES / "sets" / (name + ".als")
        reference, ref_rate = sf.read(FIXTURES / "audio" / str(rate) / (name + ".aif"))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            project = folder / "project"
            output = folder / "automated.wav"
            convert_cli(source, project, cwd=folder)
            render_cli(project, output, rate, cwd=folder)
            audio, actual_rate = sf.read(output)
        self.assertEqual((ref_rate, actual_rate), (rate, rate))
        self.assertEqual(reference.shape[1], 2)
        self.assertGreaterEqual(len(audio), len(reference))
        audio = audio[:len(reference)]
        self.assertTrue(np.isfinite(audio).all())
        np.testing.assert_array_less(np.sqrt(np.mean((audio - reference) ** 2, axis=0)), .00031)
        np.testing.assert_allclose(np.linalg.norm(audio, axis=0) / np.linalg.norm(reference, axis=0),
                                   1, atol=.001, rtol=0)

    def test_limiter_lookahead_aligns_parallel_paths_and_stems(self):
        song = parse(ROOT / "examples/Sine Send.als")
        limiter = {"kind": "limiter", "controls": {"gain_db": 0, "ceiling_db": 0, "release_ms": 100}}
        # Use the same below-ceiling signal through unequal numbers of lookahead
        # processors on the direct path, return path and Main.
        limited = json.loads(json.dumps(song))
        limited["tracks"][0]["effects"].append(limiter)
        limited["returns"][0]["effects"].append(limiter)
        limited["main"]["effects"].append(limiter)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for rate in (44100, 48000):
                for name, project in (("dry", song), ("limited", limited)):
                    render(project, folder / (name + ".wav"), rate, tail=.2, stems=folder / name)
                for dry in [folder / "dry.wav", *(folder / "dry").glob("*.wav")]:
                    other = folder / "limited.wav" if dry.parent == folder else folder / "limited" / dry.name
                    reference = sf.read(dry)[0]
                    candidate = sf.read(other)[0]
                    np.testing.assert_allclose(candidate, reference, atol=2e-6, err_msg=dry.name)


if __name__ == "__main__":
    unittest.main()
