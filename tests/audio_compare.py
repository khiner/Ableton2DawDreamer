"""Convert and render saved Sets, compare both stereo channels on the Live timeline."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent


def compare(reference, candidate, start_frame):
    ref, rate = sf.read(reference, always_2d=True)
    audio, actual_rate = sf.read(candidate, always_2d=True)
    if rate != actual_rate or ref.shape[1] != 2 or audio.shape[1] != 2:
        raise ValueError("reference and render require matching rates and stereo format")
    if start_frame < 0 or len(audio) < start_frame + len(ref):
        raise ValueError("render does not cover reference range")
    audio = audio[start_frame:start_frame + len(ref)]
    if not (np.isfinite(audio).all() and np.isfinite(ref).all()):
        raise ValueError("non-finite audio")
    metrics = []
    for channel in range(2):
        a, b = ref[:, channel], audio[:, channel]
        rms = lambda x: float(np.sqrt(np.mean(x*x)))
        m = dict(reference_peak=float(max(abs(a))), render_peak=float(max(abs(b))),
                 reference_rms=rms(a), render_rms=rms(b), residual_rms=rms(b-a))
        for label, signal in (("reference", a), ("render", b)):
            active = np.flatnonzero(abs(signal) > .001)
            m[label + "_first_above_minus60_frame"] = int(active[0]) if len(active) else None
        metrics.append(m)
    return dict(rate=rate, start_frame=start_frame, frames=len(ref), channels=metrics)


def convert_project_cli(source, project, *, cwd=None, stdout=None):
    subprocess.run([sys.executable, HERE.parent / "convert.py", source, project],
                   check=True, stdout=stdout, cwd=cwd)


def render_project_cli(project, output, rate, *options, cwd=None, stdout=None):
    subprocess.run([sys.executable, project / "render.py", output, "--rate", str(rate), *options],
                   check=True, stdout=stdout, cwd=cwd)


def render(set_path, reference, start):
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "project"
        convert_project_cli(set_path, project, stdout=sys.stderr)
        audio = Path(tmp) / "mix.wav"
        rate = sf.info(reference).samplerate
        render_project_cli(project, audio, rate, stdout=sys.stderr, cwd=tmp)
        return compare(reference, audio, round(rate * start))
