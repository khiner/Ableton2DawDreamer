"""Render options shared by portable replay and generated projects."""

import json
import math
from numbers import Integral
from pathlib import Path

DEFAULT_RATE = 48000
RATES = (44100, 48000)
GEOMETRY = ("rate", "tail", "frames", "start_beat", "end_beat")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render_settings(rate=None, tail=None, frames=None, start_beat=None, end_beat=None):
    if rate is not None and (type(rate) is not int or rate not in RATES):
        raise ValueError("sample rate must be 44100 or 48000")
    if tail is not None and (type(tail) not in (int, float) or not 0 <= tail < math.inf):
        raise ValueError("tail must be finite and nonnegative")
    if frames is not None:
        if not isinstance(frames, Integral) or isinstance(frames, bool) or frames <= 0:
            raise ValueError("frames must be a positive integer")
        frames = int(frames)
    for beat in (start_beat, end_beat):
        if beat is not None and (type(beat) not in (int, float) or not 0 <= beat < math.inf):
            raise ValueError("render bounds must be finite, nonnegative beats")
    if end_beat is not None:
        if end_beat <= (start_beat or 0):
            raise ValueError("end beat must follow start beat")
        if frames is not None or tail is not None:
            raise ValueError("--end-beat cannot be combined with --frames or --tail")
    settings = dict(rate=rate, tail=tail, frames=frames, start_beat=start_beat, end_beat=end_beat)
    return {key: val for key, val in settings.items() if val is not None}


def add_geometry(parser):
    parser.add_argument("--rate", type=int, choices=RATES, help="render sample rate in Hz")
    parser.add_argument("--tail", type=float, metavar="SECONDS", help="seconds after the last clip or scheduled note")
    parser.add_argument("--start-beat", type=float, help="first output beat, counting from zero")
    parser.add_argument("--end-beat", type=float, help="exclusive end beat, counting from zero")
    parser.add_argument("--frames", type=int, metavar="N", help="exact number of output frames")


def add_render_options(parser):
    add_geometry(parser)
    parser.add_argument("--mix-stems", type=Path, metavar="DIR", help="write contributions that sum to the mix")
    parser.add_argument("--stem-groups", type=Path, metavar="FILE", help="JSON map from track IDs to stem names")
    parser.add_argument("--sfizz-plugin", type=Path, metavar="BUNDLE", help="path to the stereo sfizz VST3")


def geometry(args):
    return {key: value for key in GEOMETRY if (value := getattr(args, key)) is not None}


def render_options(args, saved):
    if not isinstance(saved, dict):
        raise ValueError("expected an object for render settings")
    options = {key: saved.get(key) for key in GEOMETRY}
    if args.end_beat is not None:
        options["frames"] = options["tail"] = None
    elif args.frames is not None or args.tail is not None:
        options["end_beat"] = None
    options = render_settings(**(options | geometry(args)))
    options.setdefault("rate", DEFAULT_RATE)
    if args.mix_stems is not None:
        options["mix_stems"] = args.mix_stems
    if args.stem_groups is not None:
        if args.mix_stems is None:
            raise ValueError("--stem-groups requires --mix-stems")
        groups = load_json(args.stem_groups)
        if not isinstance(groups, dict):
            raise ValueError("expected a JSON object mapping track IDs to stem names")
        options["stem_groups"] = groups
    if args.sfizz_plugin is not None:
        options["sfizz_plugin"] = args.sfizz_plugin
    return options
