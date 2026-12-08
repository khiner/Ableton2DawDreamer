# Ableton2DawDreamer

Convert the Arrangement from a saved Ableton Live 12 Set (`.als`) into an editable [DawDreamer](https://github.com/dbraun/DawDreamer) project. The converter reads MIDI and audio clips, supported devices, and mixer routing. The generated project runs without Ableton Live. Python schedules MIDI and Faust approximates Live’s instruments and audio effects.

## Quickstart

Run these commands from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ableton2dawdreamer/runtime/requirements.txt
python convert.py "examples/Sine Send.als" converted
python converted/render.py mix.wav --rate 44100
```

`convert.py SET OUTPUT` requires a new destination directory. The generated directory contains `arrangement.json`, `render.py`, `requirements.txt`, Faust source, and copies of the referenced audio. Edit `arrangement.json` to change notes, device settings, track levels, pan, or sends. Move the whole directory to keep the project renderable elsewhere.

For larger examples, try [Four Voices](examples/Four%20Voices.als), [Sidebands](examples/Sidebands.als), or [Crosscurrent](examples/Crosscurrent.als). Keep the `examples/Samples` directory alongside the example Sets.

## Portable export

```sh
python -m pip install '.[render]'
ableton2dawdreamer export examples/Crosscurrent.als portable
ableton2dawdreamer render portable/arrangement.json --assets portable/assets.json --asset-root examples --output mix.wav
```

Portable export writes the arrangement and asset references without copying samples or the renderer. See [portable projects](PORTABLE.md) for options and the file format.

## Supported devices

| Category | Devices |
| --- | --- |
| MIDI effects | Pitch, Velocity, Scale, Chord, Note Length, Random, Arpeggiator, Note Echo |
| Instruments | Operator, Drift, Simpler, Drum Sampler |
| Audio effects | Utility, EQ Eight, EQ Three, Channel EQ, Auto Filter, Auto Pan-Tremolo, Delay, Filter Delay, Chorus-Ensemble, Phaser-Flanger, Shifter, Reverb, Compressor, Gate, Limiter, Redux, Saturator, Overdrive |

Device support depends on the saved controls. Turn off **Legacy Mode** in Operator and enable **Flat Response** in EQ Three. The converter supports the stock Max for Live Note Echo patch verified in Live 12.4.16, with **Sync** on or off. Turn off its MPE switch and leave the device unautomated. Operator supports clip pitch bend, channel pressure, and CC1 on supported routes. Drift supports clip channel pressure and CC1 on supported routes.

Arrangement automation supports mixer level and pan, post-fader send levels, and selected controls on Operator, Utility, Channel EQ, Auto Filter, Delay, Filter Delay, and Reverb. Compressor, Gate, and Auto Filter can use another audio or MIDI track’s **Post FX** or **Post Mixer** audio as a sidechain. Shifter’s MIDI mode accepts **Pre FX** or **Post FX** from a MIDI track.

## Prepare a Live Set

- Put the clips you want to render in Arrangement View and use a fixed tempo. Unfreeze tracks and turn monitoring off for inputs that would otherwise be active. Route tracks to Main or use **Sends Only** with post-fader sends. Route returns to Main. Use the default **Stereo Pan Mode** and leave tracks ungrouped, with track delay at zero and crossfader assignments off.
- On a MIDI track that produces audio, place MIDI effects before one supported instrument and audio effects after it. A MIDI-only track can feed Shifter. Remove clip groove and per-note expression, set note probability to 100%, and clear velocity deviation. Notes crossing a clip trim or loop start need a new onset at that boundary.
- Keep local, nonempty mono or stereo source files available at conversion time. Arrangement audio clips accept WAV, AIFF, FLAC, and Ogg. Simpler and Drum Sampler accept WAV, FLAC, and Ogg. Replace factory-pack sample references with local files. For **Simpler Snap**, keep Live’s analysis sidecar beside the WAV, for example `Glass.wav.asd` beside `Glass.wav`. The converter resolves the sample end from the sidecar and bundles the WAV with the resolved bounds.
- For Arrangement audio, keep **Hi-Q** on. The converter accepts unwarped clips and **Beats** Warp mode with **Preserve** set to **Transients**, **Loop Back-and-Forth**, and **Transient Envelope** at **100**. Warped clips need at least two Warp Markers in increasing beat and source-time order. Clip loops require Warp. The converter supports trims, clip gain, default and unshaped clip fades, plus crossfades between touching clips. Clear transposition, clip envelopes, groove, custom transient edits, and tempo-leader settings.

  DawDreamer stretches audio between saved Warp Markers with Rubber Band. Live applies its own per-transient looping and envelope, so timing and waveform can differ.

- Simpler accepts unwarped samples and **Re-Pitch** Warp with increasing markers. For warped reverse playback, use Live’s **Reverse Sample** command to create a reversed asset and save the Set with Simpler’s Reverse switch off.

Unsupported settings produce conversion diagnostics with the relevant track, clip, or device where available. To carry unsupported processing into the render, bounce it to a supported audio clip in Live before conversion.

## Render a mix and stems

```sh
python converted/render.py mix.wav --rate 48000 --stems tracks
python converted/render.py mix-with-tail.wav --tail 8
```

The renderer writes stereo 32-bit float WAV and defaults to `render.wav` if you omit the output path. `--rate` accepts only `44100` or `48000` (default). The render starts at Arrangement beat zero, preserving leading silence. `--stems DIR` also writes aligned post-fader WAVs for rendered tracks, including sends-only tracks, plus returns and Main. Filenames use the IDs in `arrangement.json`.

By default, the renderer estimates time for instrument releases, sample playback, and effect decay on the way to Main. `--tail SECONDS` sets the render end to that many seconds after the last Arrangement clip or scheduled instrument note-off, whichever comes later. Use a finite, nonnegative duration. Some effects, such as a wet frozen Delay, require an explicit tail.

Note Echo requires `--tail` if it generates repeats at 100% feedback and zero pitch shift. For that track, new notes stop and held notes are released at the last Arrangement clip end plus `SECONDS`, even if another track extends the render.

## Run the tests

From the repository root, run `python -m pip install -r tests/requirements.txt && python -m unittest discover`. Regression fixtures are in `tests/fixtures/`.
