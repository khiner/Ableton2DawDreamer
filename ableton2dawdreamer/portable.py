"""Encode and verify v1 asset bindings for portable Arrangements."""

from copy import deepcopy
import hashlib
from pathlib import Path
import re

from .convert import parse, project_output, write_json
from .runtime.cli import render_settings
from .runtime.racks import strips
from .sample_assets import project_root


def _asset_fields(song):
    def instrument_fields(instrument):
        for key in ("sample", "sfz", "tuning_file"):
            if key in instrument:
                yield instrument, key
        dependencies = instrument.get("sfz_dependencies", {})
        if not isinstance(dependencies, dict):
            raise ValueError("expected an object for sfz_dependencies")
        for relative in dependencies:
            if not isinstance(relative, str) or not relative:
                raise ValueError("expected a map-relative key in sfz_dependencies")
            # Keys describe the SFZ layout; only the binding's path selects a file.
            yield dependencies, relative
        for layer in instrument.get("sample_layers", ()):
            yield from instrument_fields(layer)

    for track in song["tracks"]:
        for clip in track.get("audio_clips", ()):
            yield clip, "sample"
        for strip in strips(track):
            if "instrument" in strip:
                yield from instrument_fields(strip["instrument"])


def _resolve(path):
    try:
        return path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"cannot resolve {path}: {error}") from error


def _root_dir(asset_root):
    root = _resolve(Path(asset_root))
    if not root.is_dir():
        raise ValueError(f"asset root is not a directory: {root}")
    return root


def _file_under_root(root, path):
    resolved = _resolve(path)
    if not resolved.is_relative_to(root):
        raise ValueError(f"asset escapes asset root: {path}")
    if not resolved.is_file():
        raise ValueError(f"asset is not a regular file: {path}")
    return resolved


def _relative_parts(path):
    if not isinstance(path, str) or any(char in path for char in "\\:\x00"):
        raise ValueError(f"expected a root-relative POSIX asset path: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"expected a root-relative POSIX asset path: {path!r}")
    return parts


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode_assets(song, asset_root):
    """Return a portable copy of a parsed Arrangement and its v1 asset manifest."""
    root = _root_dir(asset_root)
    portable = deepcopy(song)
    files = {}
    ids = {}
    for entry, key in _asset_fields(portable):
        source = Path(entry[key])
        if source not in ids:
            resolved = _file_under_root(root, root / source)
            relative = resolved.relative_to(root).as_posix()
            _relative_parts(relative)
            asset_id = "asset-" + hashlib.sha256(relative.encode("utf-8")).hexdigest()
            ids[source] = asset_id
            if asset_id not in files:
                files[asset_id] = {"path": relative, "sha256": _sha256(resolved)}
        entry[key] = {"asset": ids[source]}
    return portable, {"version": 1, "files": files}


def resolve_assets(song, manifest, asset_root):
    """Return a copy with referenced bindings verified and replaced by absolute paths.

    Extra manifest entries are not used. The caller must keep the verified root
    unchanged while using the returned paths.
    """
    if (not isinstance(manifest, dict) or type(manifest.get("version")) is not int
            or manifest["version"] != 1 or not isinstance(manifest.get("files"), dict)):
        raise ValueError("expected a version 1 asset manifest with a files object")
    root = _root_dir(asset_root)
    resolved = deepcopy(song)
    paths = {}
    for entry, key in _asset_fields(resolved):
        ref = entry[key]
        if (not isinstance(ref, dict) or ref.keys() != {"asset"}
                or not isinstance(ref["asset"], str) or not ref["asset"]):
            raise ValueError(f"expected an asset reference in {key}: {ref!r}")
        asset_id = ref["asset"]
        if asset_id not in paths:
            binding = manifest["files"].get(asset_id)
            if not isinstance(binding, dict):
                raise ValueError(f"missing asset binding: {asset_id!r}")
            digest = binding.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"expected a lowercase SHA-256 digest for asset {asset_id!r}")
            path = _file_under_root(root, root.joinpath(*_relative_parts(binding.get("path"))))
            if _sha256(path) != digest:
                raise ValueError(f"SHA-256 mismatch for asset {asset_id!r}: {binding['path']}")
            paths[asset_id] = str(path)
        entry[key] = paths[asset_id]
    return resolved


def export(source, output, *, asset_root=None, seed=0, rate=None, tail=None, frames=None, start_beat=None, end_beat=None):
    """Write arrangement.json and assets.json to a new directory without copying assets."""
    settings = render_settings(rate, tail, frames, start_beat, end_beat)
    source = Path(source).resolve()
    root = _root_dir(project_root(source.parent) if asset_root is None else asset_root)
    arrangement, manifest = encode_assets(parse(source, asset_root=root, seed=seed), root)
    if settings:
        arrangement["render"] = settings
    with project_output(output) as project:
        write_json(project / "arrangement.json", arrangement)
        write_json(project / "assets.json", manifest)
