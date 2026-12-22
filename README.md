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
| Modulators | LFO, Shaper, Envelope Follower, Expression Control, Envelope MIDI, Shaper MIDI |
| Instruments | Analog, Collision, Electric, Tension, Operator, Drift, Simpler, Sampler, Drum Sampler, Impulse, [stereo sfizz VST3](#sfizz) |
| Racks | MIDI Effect Rack, Instrument Rack, Drum Rack, Audio Effect Rack |
| Audio effects | Utility, EQ Eight, EQ Three, Channel EQ, Auto Filter, Auto Pan-Tremolo, Delay, Filter Delay, Echo, Grain Delay, Chorus-Ensemble, Phaser-Flanger, Shifter, Reverb, Resonators, Corpus, Compressor, Glue Compressor, Multiband Dynamics, Gate, Limiter, Redux, Saturator, Overdrive, Pedal, Amp, Cabinet, Drum Buss, Dynamic Tube, Erosion |

Device support depends on the saved controls. Turn off **Legacy Mode** in Operator and enable **Flat Response** in EQ Three. The converter supports the stock Max for Live Note Echo patch verified in Live 12.4.16, with **Sync** on or off. Turn off its MPE switch.

**Analog** models both oscillator, filter and amplifier paths, hard sync, sub-oscillators, noise, envelopes, LFOs, unison, mono note priority and glide. You can automate oscillator levels, filter controls, envelopes and free-running LFOs. The mod wheel controls vibrato. Channel pressure supports pitch on either oscillator. Check levels on patches with strong resonance or fast pitch sweeps. Oscillator phase, formants and random modulation can differ from Live.

**Collision and Corpus** share seven resonator models (Beam, Marimba, String, Membrane, Plate, Pipe and Tube). Collision combines mallet and noise excitation with two resonators in series or parallel. Corpus processes incoming audio and can follow MIDI pitch and gate. Attack and decay can differ from Live. Leave headroom when stacking resonators or playing dense chords.

**Electric** models the mallet, fork, damper and both pickups. It follows clip pitch bend and continuous knob automation. Strike timing, harmonic balance and level can differ from Live, especially with strong velocity modulation.

**Tension** models bowed, hammered and plucked strings, pickup, termination, four resonant bodies, filters and modulation. A slow bow can hold the string until note-off. The bouncing hammer strikes repeatedly, and the damper can excite the string on lift and return. Unison, glide and mono note priority are supported. Check bow tone, rebound timing and velocity-sensitive levels by ear. String releases taper out within 36 seconds, which can shorten notes at zero decay ratio. Per-note MPE is unsupported.

**Sampler** supports key, velocity and sample-selector zones with crossfades, four round-robin modes, forward and ping-pong sustain and release loops, envelopes, LFOs, FM/AM, voice stealing and glide. Clip controllers include pitch bend, channel pressure, CC1 and CC4. Sampler also reads per-note pitch bend, pressure and slide. You can automate sample selection, pitch, gain, pan and filter controls. Each note takes its envelope settings at the strike. Use unwarped samples and turn off Legacy Mode. Driven filters, rapid modulation and loop transitions can differ from Live. Random modulation is repeatable but uses a different sequence from Live.

**Impulse** maps eight samples to the white keys from C3 through C4. It supports linking pads 7 and 8, Trigger and Gate, saturation, filters, and velocity or random modulation. Each hit reads Start, Transpose, Stretch, pad Volume and Pan at the strike. Global Volume also affects sounds already playing. Broadband noise, extreme Stretch, steep filters and resampling can sound different from Live.

**Audio Effect Rack** runs parallel chains on tracks, returns and Main. You can nest racks. Empty chains pass dry audio.

**MIDI Effect Rack** routes each note through matching parallel chains before the instrument. Key, velocity and Chain Selector fades scale the note's velocity. Chains can contain MIDI effects or nested MIDI racks. An empty chain passes notes through. Selector, Chain Activator and rack On/Off changes apply to new notes.

**Instrument Rack** supports parallel chains and key and velocity zones with fades. **Drum Rack** supports pad receive and play notes, All Notes, choke groups and internal returns. Chains can contain supported MIDI effects, an instrument or nested rack, and audio effects.

On chains that output audio, you can automate level, pan and **Chain Activator**. In Instrument and Audio Effect Racks, the **Chain Selector** also supports automation and zone crossfades. A hard switch lets held notes and effect tails finish. Use the activator to mute a chain's output. Fast volume and pan sweeps can still differ slightly from Live.

**Modulators** can target rack macros and supported automation controls across tracks. **Remote** sets the target within its mapped range. **Mod** adds to the saved value or automation. Place Expression Control, Envelope MIDI and Shaper MIDI before the instrument. Place LFO, Shaper and Envelope Follower in the audio chain.

Envelope Follower can blend its insert signal with another track’s Pre FX, Post FX or Post Mixer output. It takes an extra render pass, with additional passes for chained detectors. Feedback is approximated with four passes and can differ from Live, especially when the loop is unstable.

Free-running oscillators start at their saved phase. Random shapes repeat with the same conversion seed. Live can start at a different phase or draw different values. Synced oscillators may also differ briefly at startup, especially with Smooth enabled. The renderer holds the last modulation value during automatic tails. Use an explicit tail to keep modulation running.

**Rack macros** retain names, values, automation, variations, and links across nested racks. In `arrangement.json`, edit the rack’s `macros` or a destination’s `macro_links`. The renderer rebuilds linked settings and envelopes on each run. Inverted ranges, switches and supported menus work, including Utility’s channel selector and Pedal’s type. A knob marked `unsupported` must stay at its saved value. Auto Filter’s filter type and circuit stay fixed.

To recall a saved variation, set the rack’s `variation` in `arrangement.json` to its name or one-based index. Excluded knobs keep their settings. Saved MIDI CC assignments are retained as metadata.

Chain solos apply only within their rack.

### Clip envelopes

Use steps, straight lines or curves. Envelopes can follow the clip loop or run on their own. An unlinked envelope with Loop off holds its last value.

**Clip modulation** on MIDI and warped audio clips works with track volume, pan, sends and supported continuous device controls. For example, a repeating clip envelope can move EQ Eight’s frequency while Arrangement automation sweeps the same band. Between clips the control follows its underlying setting. Some knob ranges and fast transitions are approximate.

**MIDI controllers** are stored once per source track in `midi_controllers`. Routes in `midi_inputs` carry notes and controllers together. Each receiving instrument uses its own bend range and modulation routes, including inside nested racks.

- **Pitch bend** works with Analog, Collision, Drift, Electric, Operator, Sampler, unwarped Simpler and Tension. Simpler’s Re-Pitch markers set playback speed even during a bend.
- **Mod wheel (CC1) and channel pressure** follow supported routes on Analog, Collision, Drift, Operator, Sampler and Tension.
- **Sustain (CC64)** holds released keys at values 64–127 after MIDI effects. A new strike takes over the same key. A pedal still down at the end releases there. Trigger samples play through, and sfizz handles the pedal itself.

### Arrangement automation

The converter follows Track Activator switches and straight or curved envelopes for mixer level, stereo and split pan, and pre- and post-fader sends. All listed audio effects support device On/Off and parameter automation. Switches and menus change in steps.

- **Crossfader** supports all seven curves, position automation and A/B assignment changes on tracks, groups and returns. Post-fader sends follow the crossfader. Pre-fader sends bypass it.
- **EQ Eight** supports band On/Off, type, frequency, gain and Q in the active channel banks, plus Scale and output gain. Adaptive Q follows the scaled gain of each bell band. Shelves keep their usual Q curve.
- **Auto Filter** supports cutoff, resonance, drive, envelope and LFO controls. **Reverb** supports decay, pre-delay, room size and modulation. **Delay** supports free time, synced divisions and offsets.
- All ten built-in instruments support parameter automation. For example, **Operator** can automate oscillator levels, tuning, feedback, envelope stages, filter controls, free LFO rate and Spread.
- All eight MIDI effects support Arrangement automation. **Velocity** reads release controls at note-off. **Note Length** and **Arpeggiator** update gates while notes sound.
  Synced arpeggios follow the transport grid when the rate changes. Free-running arpeggios start on the incoming note.
  **Note Echo** reads pitch when the repeat sounds. Timing and rounding near control changes can vary with sample rate.

Coverage varies by patch. Keep routing, oversampling, lookahead, synth algorithms and sample regions fixed. Fast changes and edits to envelopes on held notes can sound different from Live. The converter reports unsupported automation targets.

### Sidechains and effects

Compressor, Glue Compressor, Multiband Dynamics, Gate, and Auto Filter can use another track's **Pre FX**, **Post FX** or **Post Mixer** audio as a sidechain. Corpus and Shifter accept MIDI from **Pre FX** or **Post FX** on a MIDI track.

- **Glue Compressor** supports threshold, ratio, attack, release including Auto, range, makeup, Dry/Wet, Soft Clip, and sidechain EQ. Listen and Oversampling use their saved settings.
- **Multiband Dynamics** supports both crossovers, above and below thresholds and ratios, per-band gain and timing, Peak/RMS detection, Soft Knee, Amount, Time, and external sidechains. Split switches, Solo and Listen use their saved settings.
- **Echo** supports Stereo, Ping Pong and Mid/Side, linked or independent times, feedback, filters, modulation, character controls and all three reverb positions. The renderer limits resonant gain and reverb in the feedback loop to prevent runaway repeats. Long decays, noise, wobble and rapid time changes can sound different. Set an explicit render length for continuous noise or feedback at 100% or higher.
- **Grain Delay** supports free and synced timing, Spray, Frequency, Pitch, Random Pitch, Feedback and Dry/Wet. Each grain takes its pitch and delay settings at the start. Rendering is deterministic. Live’s grain timing can vary between exports even with Spray and Random Pitch at zero. Short delays at extreme pitches can also differ.
- **Resonators** supports both modes, all five voices with per-voice enable, tuning and gain, the input filter, Constant, Decay, Color, Width, Dry/Wet, and output gain. **Use Current Scale** follows the active audio or MIDI clip’s saved scale and uses the saved Set scale between clips. Overlapping clips must share a scale when this setting is on. Clips with Scale disabled use the chromatic note controls. Resonators also reads the Set’s saved periodic tuning.
- **Amp** models all seven amplifiers with gain, tone controls, presence and volume. **Cabinet** combines five speakers, three mic positions and two mic types. Both support mono or dual mono and Dry/Wet. Distortion, phase and far-mic reflections can differ from Live.
- **Pedal** supports Overdrive, Distortion and Fuzz, gain, output, the three EQ bands, Mid Frequency, Sub, and Dry/Wet. Oversampling uses its saved setting.
- **Drum Buss** supports compression, all three drive types, Crunch, Damp, Transients, Boom and Boom Audition, input trim, output gain, and Dry/Wet. Hard drive, compression, transient shaping, and Boom response can differ from Live.
- **Dynamic Tube** supports Types A, B, and C, Drive, Bias, Envelope with Attack and Release, Tone, output gain, and Dry/Wet. Hi-Quality uses its saved setting.
- **Erosion** supports the current Live device (`Erosion2`) with Amount, Frequency, Filter Width, sine/noise blend, and stereo width. The renderer uses repeatable noise, and moving Frequency can differ from Live.

## Prepare a Live Set

- Put clips in Arrangement View and use a fixed tempo. Track Delay accepts positive or negative offsets up to one second, in milliseconds or samples.
- Saved solos follow **Audio To** and **MIDI To**. Soloing a source leaves independent **Audio From** and **MIDI From** listeners silent. **Solo in Place** keeps sends from soloed tracks audible. Soloing a group or return preserves its inputs. Sidechain sources keep feeding their detectors.
- **Frozen tracks** play Live’s saved audio, including effect tails. Freeze tracks with unsupported instruments or plug-ins and save the Set. Keep the files in `Samples/Processed/Freeze` available at conversion time. The mixer and sends remain editable. To edit the original notes or devices, unfreeze the track in Live before conversion.
- Route tracks to Main, nested groups, another audio track’s **Track In**, or **Sends Only**. Returns can feed Main, other returns or both. Pre-fader and post-fader sends support automation. Avoid feedback loops, including self-sends.
- A grouped track’s post-fader sends follow the volume and pan of each group it feeds. Pre-fader sends bypass those controls. Muting a group silences both kinds of send.
- For internal audio routing, set the receiving track to **Monitor In** or arm it with **Auto**. Its monitored input replaces its clips. **Audio From** can tap **Pre FX**, **Post FX** or **Post Mixer**. If you also route the source’s **Audio To** to this track, both signals add. Turn monitoring off for external inputs.
- For internal MIDI routing, use **MIDI From** at **Pre FX** or **Post FX**, or **MIDI To** at **Track In**. A MIDI-only track can feed several instruments, Corpus or Shifter. Muting the source cuts **MIDI To**. Its **Pre FX** and **Post FX** taps stay active.
- On a connected MIDI receiver, **Monitor In** replaces local clips with incoming MIDI. Armed **Auto** plays both. **Off** and unarmed **Auto** play only local clips. External MIDI input, device-specific destinations and feedback loops are unsupported.
- On a MIDI track that produces audio, place MIDI effects before one supported instrument and audio effects after it. Keep per-note expression only on tracks where every instrument is Sampler.
- MIDI clips use the saved Groove Pool pattern, including quantization, timing, velocity, random timing and global amount. Trims skip earlier attacks. Loop wraps cut sustained notes, except pickups that start before the loop and extend past its end.
- Conversion writes one repeatable take into the editable notes. Note probability and velocity deviation reroll on each loop, while groove timing repeats. **Play All** and **Play One** use the group’s chance once per pass. A successful draw plays all members or picks one at random. Pass `--seed 42` to `convert.py` or `ableton2dawdreamer export` to change the take (default `0`). Random choices can differ from Live.
- Keep local, nonempty mono or stereo source files available at conversion time. Arrangement audio clips, Sampler and Impulse accept WAV, AIFF, FLAC, and Ogg. Simpler and Drum Sampler accept WAV, FLAC, and Ogg. Replace factory-pack sample references with local files. For **Simpler Snap**, keep Live’s analysis sidecar beside the WAV, for example `Glass.wav.asd` beside `Glass.wav`. The converter resolves the sample end from the sidecar and bundles the WAV with the resolved bounds.
- For Arrangement audio, keep **Hi-Q** on. Clips support trims, gain, coarse and fine pitch, default and custom fades, and crossfades between touching clips. With Warp off, transposition changes playback speed and clip envelopes stay inactive.
- Warped Arrangement clips support **Beats**, **Tones**, **Texture** and **Re-Pitch**, clip loops, gain envelopes and Groove Pool patterns. Use at least two Warp Markers in increasing beat and source-time order. Keep tempo-leader mode off. **Complex** and **Complex Pro** are unsupported.
- In **Beats**, **Tones** and **Texture**, pitch envelopes can loop independently. Keep the sample’s `.asd` file beside it during conversion if available. Without it, the renderer estimates Beats attacks and matches similar waveforms to place Tones grain boundaries.
- **Beats** supports edited transients, all **Preserve** divisions, all three transient loop modes and **Transient Envelope**. Check short repeats and clips trimmed between attacks by ear.
- **Tones** and **Texture** use the saved **Grain Size**. Texture’s **Fluctuation** is repeatable with the same `--seed`, but the grain sequence differs from Live. Check fast pitch bends and clips rendered at a different sample rate from the source by ear.
- **Re-Pitch** links pitch to playback speed between markers. Clip transposition and pitch envelopes have no effect. Check abrupt groove or speed changes by ear.
- Simpler accepts unwarped samples and **Re-Pitch** Warp with increasing markers. For warped reverse playback, use Live’s **Reverse Sample** command to create a reversed asset and save the Set with Simpler’s Reverse switch off.

Unsupported settings produce conversion diagnostics with the relevant track, clip, or device where available. To carry unsupported processing into the render, bounce it to a supported audio clip in Live before conversion.

### SFZ to Drum Rack

Build a native Live 12 Drum Rack from an sfizz drum map without installing the plug-in.

```sh
python -m pip install .
ableton2dawdreamer drum-rack "Kit.sfz" "Kit.adg"
```

Drag the new `.adg` onto a MIDI track. Each mapped note gets a pad. Multisampled or looping voices use Sampler. Other single samples use Simpler in Classic mode. SFZ C4 is MIDI 60, displayed as C3 in Live.

The preset references the original samples by absolute path. Use **Collect All and Save** in Live before moving the Set. For relative includes or samples above the SFZ folder, pass `--asset-root` with the library root.

- Supports local mono/stereo WAV, FLAC and Ogg, relative includes, simple `#define` substitutions, key and velocity ranges, velocity crossfades, gain, pan, tuning, sample bounds, and attack and release. Sampler preserves `loop_continuous` and `loop_sustain` using explicit SFZ loop points or the first embedded WAV loop, falling back to the sample region if neither is set. Continuous loops repeat during release; sustain loops stop repeating at note-off.
- Complete sequential takes use Sampler round robin. Sparse or overlapping sequences share a MIDI take counter within each voice, including silent steps. Random takes get equal probabilities. Linked random mic layers share one choice across the pad (up to 24 takes with matching intervals). Separate SFZ outputs mix to stereo.
- A shared `sw_last` keyswitch bank becomes an **Articulation** macro with named chains and the SFZ default. Use the macro instead of playing the original keyswitch notes.
- For pedal-switched pads, MIDI-map CC4 or CC64 to the labeled rack macro in Live, or automate it. Compatible layers use Sampler’s sample selector. Other CC conditions and crossfades use their initial values. External MIDI assignments belong to the Set.
- Velocity curves are approximate. Directed chokes become mutual choke groups, and groups that share a pad are merged. The converter reports approximations, omitted tone settings, and mixer controls fixed at their initial values. Envelope times outside Live’s supported range are limited when writing the preset.

SFZ `trigger=release_key` uses a Note Length effect in Note Off mode to play a one-shot at key-up with the original strike velocity. Pedal-deferred `trigger=release` and polyphonic aftertouch regions are not supported and stop conversion. Use sfizz for those articulations, keyswitches, or more complex controller behavior.

### sfizz

In Live, load your `.sfz` in **sfizz 1.2.3 stereo VST3** and save the Set. Install the same plug-in on each rendering machine.

**macOS** — Save the [unsigned package](https://github.com/sfztools/sfizz-ui/releases/download/1.2.3/sfizz-1.2.3-macos.pkg) to Downloads, then install the VST3 for your account.

```sh
tmp=$(mktemp -d) &&
pkgutil --expand-full "$HOME/Downloads/sfizz-1.2.3-macos.pkg" "$tmp/sfizz" &&
ditto "$tmp/sfizz/sfz-tools-sfizz-vst3-bundle.pkg/Payload/sfizz.vst3" "$HOME/Library/Audio/Plug-Ins/VST3/sfizz.vst3"
```

Set the plug-in path in each new shell before rendering or running native tests.

```sh
export A2DD_SFIZZ_PLUGIN="$HOME/Library/Audio/Plug-Ins/VST3/sfizz.vst3"
python converted/render.py mix.wav --tail 2 --sfizz-plugin "$A2DD_SFIZZ_PLUGIN"
```

- Keep samples, includes and `.scl` tunings in place through export. Use relative paths in SFZ maps and pass `--asset-root` to `convert.py` for dependencies outside the map folder.
- Clip pitch bend, channel pressure and CC0–119 are supported. MPE and plug-in automation are unsupported.
- Specify `--tail`, `--frames` or `--end-beat`. For clips without controller events, a 512-sample Live buffer matches the renderer.

## Render a mix and stems

```sh
python converted/render.py mix.wav --rate 48000 --mix-stems contributions
python converted/render.py mix-with-tail.wav --tail 8 --stems taps
python converted/render.py excerpt.wav --start-beat 1 --end-beat 4
```

The renderer writes stereo float WAVs. Beat ranges count from zero and exclude the end beat. Earlier audio runs through the effects before the renderer trims the mix and stems. Use `--end-beat` without `--frames` or `--tail`.

`--mix-stems DIR` writes track contributions that sum to the mix. To combine tracks, add `--stem-groups roles.json` with a file mapping track IDs to stem names, such as `{"MidiTrack12": "Keys", "MidiTrack999": "Keys"}`.

Use `--stems DIR` for separate post-fader track, group, return, and Main taps. As in Live’s individual track exports, tracks and groups are tapped before their own Track Delay. Return taps include their delay.

Mix stems attribute shared group, send and Main processing to the source tracks. Shared Compressors, Gates and Multiband Dynamics apply the full bus’s gain changes to each contribution, including any external sidechain blend. Glue Compressor uses the same approach with **Soft Clip** off. Other nonlinear stages share the differences between successive input prefixes in arrangement order and reverse order.

The default render length includes estimated effect tails. `--tail SECONDS` sets how long to render after the last clip or scheduled note. Use `--frames N` for an exact length from the chosen start. Some settings, including fully wet frozen Delay and unbounded Note Echo, require an explicit end.

For the closest match, render unwarped clips at their source rate. Unity-gain playback through nested groups and a two-track sum matched Live 12.4.17 sample for sample in tests at 44.1 and 48 kHz. Hi-Q resampling, rapid pan changes, short fades and device processing can introduce differences.

## Run the tests

From the repository root, run `python -m pip install -r tests/requirements.txt && python -m unittest discover`. Regression fixtures are in `tests/fixtures/`. [Set `A2DD_SFIZZ_PLUGIN`](#sfizz) to enable native sfizz tests. Run those alone with `python -m unittest -v tests.test_sfizz.SfizzNativeTests`.
