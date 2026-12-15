"""Export and replay portable Ableton Live Arrangements."""

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from .convert import add_source_options
from .portable import export, resolve_assets
from .runtime.cli import add_geometry, add_render_options, geometry, load_json, render_options


def _render(args):
    song = resolve_assets(load_json(args.arrangement), load_json(args.assets), args.asset_root)
    try:
        from .runtime.render import render
    except ImportError as error:
        raise ValueError(f"renderer unavailable; install ableton2dawdreamer[render]: {error}") from error
    render(song, args.output, **render_options(args, song.get("render", {})))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export", help="export an Arrangement and its asset manifest")
    add_source_options(exporter)
    exporter.add_argument("--asset-root", type=Path, help="directory containing the source assets (default: Live project)")
    add_geometry(exporter)
    rack = commands.add_parser("drum-rack", help="convert an SFZ drum map to a Live 12 Drum Rack")
    rack.add_argument("sfz", type=Path, metavar="KIT.sfz")
    rack.add_argument("output", type=Path, metavar="KIT.adg")
    rack.add_argument("--asset-root", type=Path, help="sample library root (default: SFZ directory)")
    rack.add_argument("--skip-articulations", action="store_true",
                      help="omit release triggers and use zero polyphonic pressure")
    renderer = commands.add_parser("render", help="render a portable Arrangement to WAV")
    renderer.add_argument("arrangement", type=Path)
    renderer.add_argument("--assets", required=True, type=Path, metavar="FILE")
    renderer.add_argument("--asset-root", required=True, type=Path, metavar="DIR")
    renderer.add_argument("--output", required=True, type=Path, metavar="WAV")
    add_render_options(renderer)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            export(args.set, args.output, asset_root=args.asset_root, seed=args.seed, **geometry(args))
        elif args.command == "drum-rack":
            from .drum_rack import write_drum_rack
            for warning in write_drum_rack(args.sfz, args.output, asset_root=args.asset_root,
                                           skip_articulations=args.skip_articulations):
                print(f"warning: {warning}", file=sys.stderr)
        else:
            _render(args)
    except (ValueError, OSError, RuntimeError, ET.ParseError, EOFError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
