# Portable projects

`ableton2dawdreamer export SET OUTPUT` requires a new output directory. It writes `arrangement.json` and `assets.json`. The asset root defaults to the enclosing Live project or the Set's parent; use `--asset-root` when referenced files live elsewhere. Replay needs the same layout under its asset root, but not the original Set. Install with `python -m pip install .` for export only, or `python -m pip install '.[render]'` to render.

Export can save `--rate`, `--start-beat`, `--end-beat`, `--tail`, and `--frames` in the arrangement's `render` object. Render flags override them. See `ableton2dawdreamer render --help` for output and stem options, or [sfizz playback](README.md#sfizz) for plug-in requirements.

## Asset bindings

`assets.json` is a versioned map of asset IDs to root-relative POSIX paths and SHA-256 hashes:

```json
{"version": 1, "files": {"<id>": {"path": "samples/kick.wav", "sha256": "<sha256>"}}}
```

The arrangement references a file as `{"asset": "<id>"}`. References replace audio clip and instrument `sample` fields, `sfz` and `tuning_file` fields, and values in `sfz_dependencies` (whose keys are relative to the map). Only referenced files are read. Replay checks that they are inside the asset root and match their hashes.
