"""Render options shared by portable replay and generated projects."""

import json
import math

DEFAULT_RATE = 48000
RATES = (44100, 48000)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render_settings(rate=None, tail=None):
    if rate is not None and (type(rate) is not int or rate not in RATES):
        raise ValueError("sample rate must be 44100 or 48000")
    if tail is not None and (type(tail) not in (int, float) or not 0 <= tail < math.inf):
        raise ValueError("tail must be finite and nonnegative")
    return {key: val for key, val in dict(rate=rate, tail=tail).items() if val is not None}


def add_geometry(parser):
    parser.add_argument("--rate", type=int, choices=RATES, help="render sample rate in Hz")
    parser.add_argument("--tail", type=float, metavar="SECONDS", help="seconds after the last clip or scheduled note")


def render_options(args, saved):
    if not isinstance(saved, dict):
        raise ValueError("expected an object for render settings")
    options = render_settings(**{
        key: getattr(args, key) if getattr(args, key) is not None else saved.get(key)
        for key in ("rate", "tail")
    })
    options.setdefault("rate", DEFAULT_RATE)
    return options
