"""Render the adjacent converted arrangement."""

import argparse
import math
from operator import index
from pathlib import Path
from typing import NamedTuple
from zlib import crc32

import dawdreamer as daw
import numpy as np
import soundfile as sf

from . import (ROOT, audio_clips, dsp_file, eq8_source, impulse, instruments, midi_sidechain,
               operator_controllers, operator_oversample, physical, racks, sfizz, voice_schedule)
from . import mix_stems as stem_export
from .automation import (
    LATENCY_ALIGNED_AUTOMATION, automate, control_values, effect_automation_block, mixer_has_gain, operator_lane_stride,
)
from .cli import add_render_options, load_json, render_options
from .midi import UnboundedNoteEcho, apply_midi
from .resonators_source import tuned_source
from .routing import enabled_inserts, track_order
from .tails import effect_latency, effect_tail


class Signal(NamedTuple):
    processor: daw.ProcessorBase
    end: float  # Last audible time in seconds, before latency compensation.
    latency: int = 0  # Accumulated processor latency in project-rate frames.


def clip_and_note_ranges(track, parts):
    if "audio_clips" in track:
        return [(clip["start"], clip["end"]) for clip in track["audio_clips"]]
    return [(note[2], note[2] + note[3]) for _, _, notes, _ in parts for note in notes]


def erosion_clocks(schedules, tracks, returns, main, frames_per_beat):
    ranges = {key: clip_and_note_ranges(track, parts) for key, (track, parts) in schedules.items()}
    # A bus hears the union of routed clips and notes, even inside silent source PCM.
    def has_level(strip):
        return mixer_has_gain(strip["level"], strip.get("automation", {}).get("level"))

    audible = [track for track in tracks if has_level(track)]
    main_ranges = [span for track in audible if track["direct"] for span in ranges[track["id"]]]
    for bus in returns:
        key = bus["id"]
        routed = [span for track in audible
                  if mixer_has_gain(track["sends"].get(key, 0), track.get("send_automation", {}).get(key))
                  for span in ranges[track["id"]]]
        ranges[key] = routed
        if bus["direct"] and has_level(bus):
            main_ranges.extend(routed)
    ranges[main["id"]] = main_ranges
    for bus in (*tracks, *returns, main):
        resets, stop = [[0, 0]], 0
        for start, end in sorted(ranges[bus["id"]]):
            begin, finish = (audio_clips.timeline_frame(beat, frames_per_beat) for beat in (start, end))
            if finish <= begin:
                continue
            if begin > stop:
                resets.append([begin / frames_per_beat, 1 - resets[-1][1]])
            stop = max(stop, finish)
        if len(resets) > 1:
            for strip in racks.strips(bus, audio_only=True):
                yield strip["id"], resets


def render(song, output, rate, tail=None, root=ROOT, stems=None, *,
           frames=None, mix_stems=None, stem_groups=None, sfizz_plugin=None):
    """Render from beat zero; frames overrides the inferred output length."""
    if rate not in (44100, 48000):
        raise ValueError("sample rate must be 44100 or 48000")
    if tail is not None and (not math.isfinite(tail) or tail < 0):
        raise ValueError("tail must be finite and nonnegative")
    if frames is not None:
        try:
            if isinstance(frames, (bool, np.bool_)):
                raise TypeError
            frames = index(frames)
        except TypeError:
            raise ValueError("frames must be a positive integer") from None
        if frames < 1:
            raise ValueError("frames must be a positive integer")
    if stem_groups is not None and mix_stems is None:
        raise ValueError("stem groups require a mix-stem directory")
    tracks, returns, main_strip = song["tracks"], song["returns"], song["main"]
    if mix_stems is not None:
        track_ids = [track["id"] for track in tracks]
        roles = stem_export.roles_for(track_ids, stem_groups)
        mix_stems = stem_export.destination(mix_stems, output, stems)
    estimate_tail = tail is None and frames is None
    tempo = song["tempo"]
    # Erosion derives reset automation per render. Copy inserts before adding lanes.
    inserts = {strip["id"]: [(i, fx.copy()) for i, fx in enabled_inserts(strip)]
               for strip in racks.strips(*tracks, *returns, main_strip)}
    effects = [fx for stages in inserts.values() for _, fx in stages]
    graph = []
    recorded = {}

    def connect(processor, inputs=(), end=0, added_latency=0, align=True):
        target = max((signal.latency for signal in inputs), default=0)
        parents = []
        for i, signal in enumerate(inputs):
            source = signal.processor.get_name()
            frames = target - signal.latency
            if frames and align:
                delay = engine.make_faust_processor(f"{processor.get_name()}-align-{i}")
                delay.set_dsp_string(
                    f'import("stdfaust.lib"); process = par(ch, 2, de.delay({frames}, {frames}));'
                )
                graph.append((delay, [source]))
                source = delay.get_name()
            parents.append(source)
        graph.append((processor, parents))
        return Signal(processor, end, target + added_latency)

    def playback(name, audio, end=0):
        return connect(engine.make_playback_processor(name, audio), end=end)

    def mix(name, inputs):
        if not inputs:
            return playback(name, np.zeros((2, 1), dtype=np.float32))
        # Keep connected zero-gain sources when the whole bus is silent.
        active = [(signal, gain) for signal, gain in inputs if gain]
        edges = active or inputs
        processor = engine.make_add_processor(name, [gain for _, gain in edges])
        return connect(processor, [s for s, _ in edges], max((s.end for s, _ in active), default=0), align=bool(active))

    def make_effect(host, name, kind, input_count, controls, automation, *, dsp_source=None, frame_offset=0):
        processor = host.make_faust_processor(name)
        processor.compile_flags = [*processor.compile_flags, "-I", str(ROOT)]
        if dsp_source is not None:
            processor.set_dsp_string(dsp_source)
        elif kind == "corpus":
            processor.set_dsp_string(physical.source(kind, controls, automation, midi=input_count == 2))
            controls = {}
        elif kind in ("eq8", "eq8_os"):
            controls = eq8_source.configure(processor, kind, controls)
        else:
            dsp_kind = "mixer" if kind == "send" else kind
            processor.set_dsp(str(dsp_file(dsp_kind)))
        params = {p["label"]: p for p in processor.get_parameters_description()}
        if (processor.get_num_input_channels(), processor.get_num_output_channels()) != (2 * input_count, 2):
            raise ValueError(f"{name}: expected a stereo Faust effect")
        for key, value in controls.items():
            param = params.get(key)
            if param is None:
                raise ValueError(f"{name}: unknown {kind} control {key}")
            low, high = param["min"], param["max"]
            if (
                not math.isfinite(value)
                or (value < low and not math.isclose(value, low, rel_tol=1e-6))
                or (value > high and not math.isclose(value, high, rel_tol=1e-6))
            ):
                raise ValueError(f"{name}: {key}={value} outside [{low}, {high}]")
            if not processor.set_parameter(param["index"], value):
                raise ValueError(f"{name}: could not set {key}={value}")
        # Erosion has controls at both the write head and the compensated read head.
        output_offset = effect_latency({"kind": kind}, rate) if kind == "erosion" else 0
        automate(processor, name, kind, params, automation, tempo=tempo, rate=rate, sample_rate=rate,
                 frame_offset=frame_offset, output_offset=output_offset)
        return processor

    def dsp(name, kind, sources, controls, automation=None, added_latency=0, *,
            shared=None, detector=None, dsp_source=None):
        frame_offset = max(signal.latency for signal in sources) if kind in LATENCY_ALIGNED_AUTOMATION else 0
        processor = make_effect(engine, name, kind, len(sources), controls, automation, dsp_source=dsp_source,
                                frame_offset=frame_offset)
        output = connect(processor, sources, sources[0].end, added_latency)
        if shared is not None:
            stem_export.watch(*sources, output)
            shared.append(stem_export.Stage(kind, controls, automation, tuple(sources), output, detector, dsp_source,
                                             frame_offset))
        return output

    output_ids = {strip["id"] for strip in (*tracks, *returns, main_strip)}
    taps = {}
    midi_taps = {}
    midi_controls = []

    def strip(track, source, midi_start=0, *, shared=None):
        key = track["id"]
        for i, effect in inserts[key]:
            name = f"{key}-effect-{i}"
            if effect["kind"] == "audio_rack":
                paths, branches = [], []
                for chain in effect["chains"]:
                    gain = racks.selector_gain(effect, chain)
                    if not gain:
                        continue
                    stages = [] if shared is not None else None
                    paths.append((strip(chain, source, midi_start, shared=stages), gain))
                    branches.append((stages, gain))
                output = mix(name, paths or [(source, 0)])
                if shared is not None:
                    stem_export.watch(source, output)
                    shared.append(stem_export.Parallel((source,), output, branches))
                source = output
                continue
            controls = effect["controls"]
            lanes = effect.get("automation")
            inputs = [source]
            detector = effect.get("sidechain")
            if detector:
                inputs.append(taps[detector["track"], detector["tap"]])
            if effect["kind"] == "erosion":
                # Independent noise per insert, repeatable across mix-stem passes.
                controls = controls | {"stream": crc32(name.encode()) & 0x7fffff}
            if "midi_source" in effect:
                midi = effect["midi_source"]
                notes, bend = midi_taps[midi["track"], midi["tap"]]
                notes = [note for note in notes if note[2] >= midi_start]
                tuning = midi_sidechain.tuning(effect["kind"], midi, notes, bend, rate, tempo)
                control = playback(name + "-midi", tuning)
                midi_controls.append((control.processor, tuning))
                inputs.append(control)
            source = dsp(name, effect["kind"], inputs, controls, lanes, effect_latency(effect, rate),
                         shared=shared, detector=detector["track"] if detector else None,
                         dsp_source=tuned_source(effect["tuning"]) if "tuning" in effect else None)
            if estimate_tail:
                end = source.end
                if (detector and any(control_values(controls, lanes, "listen"))
                        and any(control_values(controls, lanes, "detector_mix", 1))
                        and any(control_values(controls, lanes, "detector_gain", 1))):
                    # Listen makes the detector audible, including its own tail.
                    end = max(end, inputs[1].end)
                source = source._replace(end=end + effect_tail(effect, rate))
        taps[key, "PostFxOut"] = source
        mixer = dsp(key + "-mixer", "mixer", [source], {"level": track["level"], "pan": track["pan"]},
                    track.get("automation"), shared=shared)
        if stems is not None and key in output_ids:
            mixer.processor.record = True
            recorded[key] = mixer
        taps[key, "PostMixerOut"] = mixer
        return mixer

    seconds_per_beat = 60 / tempo

    midi_sources = (effect["midi_source"] for effect in effects if "midi_source" in effect)
    routed_midi = {(source["track"], source["tap"]) for source in midi_sources}
    schedules = {}
    clip_end = max((clip["end"] for track in tracks for clip in track.get("audio_clips", [])), default=0)
    arrangement_end = max(song["end"], clip_end)
    music_end = arrangement_end * seconds_per_beat
    leaves = {}
    children = {}

    def schedule(track, notes, echo_end):
        key, patch = track["id"], track["instrument"]
        if "chains" in patch:
            routed = list(racks.branches(patch, notes, tempo, arrangement_end, echo_end))
            children[key] = routed
            return [part for chain, selected, _ in routed for part in schedule(chain, selected, echo_end)]
        if "sample_layers" in patch:
            layers = ((f"{key}-layer-{i}", layer, active) for i, layer in enumerate(patch["sample_layers"])
                      if (active := instruments.layer_notes(layer, notes)))
        else:
            layers = [(key, patch, notes)]
        parts = []
        for name, part, active in layers:
            instruments.validate_instrument_notes(part, active, tempo)
            end = max((n[2] + n[3] for n in active), default=0) * seconds_per_beat
            parts.append((name, part, active, end))
        leaves[key] = parts
        return parts

    for track in tracks:
        key = track["id"]
        if "audio_clips" in track:
            schedules[key] = track, []
            continue
        patch = track.get("instrument")
        enabled = patch is None or patch.get("enabled", True)
        post_fx = (key, "PostFxOut")
        notes = []
        echo_end = None
        while True:
            try:
                if enabled or post_fx in routed_midi:
                    notes = racks.post_fx(track, track["notes"], tempo, arrangement_end, echo_end)
                parts = schedule(track, notes if enabled else [], echo_end) if patch else []
                break
            except UnboundedNoteEcho as error:
                if estimate_tail or echo_end is not None:
                    raise UnboundedNoteEcho(f"{track['name']}: {error}") from None
                echo_end = arrangement_end + tail / seconds_per_beat if tail is not None else frames / (rate * seconds_per_beat)
        schedules[key] = track, parts
        bend = track.get("midi_controllers", {}).get("bend")
        if (key, "PreFxOut") in routed_midi:
            midi_taps[key, "PreFxOut"] = apply_midi(track["notes"], [], tempo), bend
        if post_fx in routed_midi:
            midi_taps[post_fx] = [note[:4] for note in notes], bend
        if echo_end is None:
            music_end = max(music_end, max((part[3] for part in parts), default=0))
    if any(effect["kind"] == "erosion" for effect in effects):
        for key, clock in erosion_clocks(schedules, tracks, returns, main_strip, rate * seconds_per_beat):
            for _, effect in inserts[key]:
                if effect["kind"] == "erosion":
                    effect["automation"] = dict(effect.get("automation", {}), clock_reset=clock)
    host_block = effect_automation_block(effects, tempo, rate)
    if any(effect["kind"] in LATENCY_ALIGNED_AUTOMATION and effect.get("automation") for effect in effects):
        # Keep delayed automation knots on a host boundary as well.
        host_block = math.gcd(host_block, *(effect_latency(effect, rate) for effect in effects))
    engine = daw.RenderEngine(rate, host_block)
    engine.set_bpm(tempo)
    # Give isolated voices enough read-ahead for the decimator and for every
    # lookahead window that could affect the requested prefix of the mix.
    render_limit = None
    if not estimate_tail:
        output_frames = frames if frames is not None else max(1, round((music_end + tail) * rate))
        latency_bound = sum(effect_latency(effect, rate) for effect in effects)
        render_limit = (output_frames + latency_bound + 128) / rate

    def instrument_source(track_name, part, release, host, nodes, sample_rate, bend=None, drift_controllers=None):
        key, instrument, notes, note_end = part
        kind = instrument["kind"]
        if kind in physical.STRIKE_CONTROLLERS:
            notes = physical.strike_notes(notes, sample_rate, tempo, instrument)
        if (kind == "analog" or kind in physical.STRIKE_CONTROLLERS) and not instrument.get("mono_schedule"):
            # Never allocate more independent synth voices than note attacks.
            instrument = dict(instrument, voices=min(instrument["voices"], max(1, len(notes))))
        controls = instrument["controls"]

        def voice(name, **options):
            patch = dict(instrument, **options) if options else instrument
            processor = instruments.make_instrument(host, name, patch, root, sample_rate, neutral_unrouted_hosts=True)
            if patch.get("automation") and not options.get("sample_host_voices"):
                params = {p["label"]: p for p in processor.get_parameters_description()}
                automate(processor, track_name, kind, params, patch["automation"],
                         tempo=tempo, rate=rate, sample_rate=sample_rate, bend=bend,
                         drift_controllers=drift_controllers)
            return processor

        def connect_voice(processor, buffer=None, suffix="_controls"):
            parents = []
            if buffer is not None:
                source = host.make_playback_processor(processor.get_name() + suffix, buffer)
                nodes.append((source, []))
                parents.append(source.get_name())
            nodes.append((processor, parents))
            return processor

        def voice_bank(buffers, label, **options):
            voices = []
            for index, buffer in enumerate(buffers):
                name = f"{key}-{label}-{index}"
                connect_voice(voice(name, **options), buffer)
                voices.append(name)
            mixer = host.make_add_processor(key, [1] * len(voices))
            nodes.append((mixer, voices))
            return mixer

        if kind == "operator_fm" and not controls.get("opFilter") and not voice_schedule.active_carriers(controls):
            return connect_voice(host.make_playback_processor(key, np.zeros((2, 1), dtype=np.float32)))
        scheduled = instrument.get("mono_schedule")
        if kind == "drum_sampler":
            buffer = instruments.drum_trigger_buffer(notes, tempo, sample_rate)
            return connect_voice(voice(key, drum_host_triggers=True), buffer, "_drum_triggers")
        if ((instrument.get("sample_dsp") == "sample_gate" and not scheduled)
                or (scheduled and scheduled.get("poly_glide"))):
            retrigger = controls if instrument.get("sample_retrigger") else None
            buffers = instruments.sample_glide_buffers(notes, tempo, sample_rate,
                                                       scheduled or {"glide": 0}, release,
                                                       retrigger_controls=retrigger)
            return voice_bank(buffers, "glide", sample_host_voices=True)

        poly_glide = instrument.get("poly_glide")
        slots = voice_schedule.allocate(instrument, notes, tempo, sample_rate, release)
        glide = instruments.poly_glide_buffer(notes, tempo, sample_rate) if poly_glide else None
        if slots:
            limit_frames = None if render_limit is None else math.ceil(render_limit * sample_rate)

            def slot_buffers():
                for slot in slots:
                    buffer = voice_schedule.control_buffer(slot, sample_rate, release, limit_frames)
                    if glide is not None:
                        lane = glide[0, :buffer.shape[1]]
                        buffer = np.vstack((buffer, np.pad(lane, (0, buffer.shape[1] - len(lane)))))
                    yield buffer

            return voice_bank(slot_buffers(), "voice", explicit_voice=True)
        processor = voice(key)
        if kind == "drift" and (controls.get("driftDepth") or controls.get("lfoShape") in (5, 6)) and notes:
            frames = max(1, math.ceil((note_end + release)*sample_rate) + 1)
            clock = np.arange(frames, dtype=np.float32)/sample_rate
            clock_name = next(p["name"] for p in processor.get_parameters_description() if p["label"] == "driftClock")
            if not processor.set_automation(clock_name, clock):
                raise ValueError(f"{track_name}: could not schedule Drift note variation")
        inputs = 3 if scheduled else int(bool(poly_glide))
        if (processor.get_num_input_channels(), processor.get_num_output_channels()) != (inputs, 2):
            raise ValueError(f"{track_name}: expected a stereo Faust instrument")
        if scheduled:
            if render_limit is not None:
                release = min(release, max(0, render_limit - note_end))
            control = instruments.mono_control_buffer(notes, tempo, sample_rate, scheduled, release)
            return connect_voice(processor, control)
        feedback_steps = set()
        frames_per_beat = seconds_per_beat*rate
        if kind == "operator_fm":
            for lane, points in instrument.get("automation", {}).items():
                if lane.startswith("opFeedback"):
                    feedback_steps.update(math.ceil(current[0]*frames_per_beat)
                                          for previous, current in zip(points, points[1:])
                                          if previous[0] == current[0] and previous[1] != current[1])
        for pitch, velocity, start, duration in notes:
            # Seconds scheduling keeps MIDI onsets at sample resolution.
            onset, length = start*seconds_per_beat, duration*seconds_per_beat
            frame = round(start*frames_per_beat, 8)
            lower = math.floor(frame)
            if lower in feedback_steps and frame != lower:
                # Keep a preceding feedback step ahead of the off-grid note
                # when native MIDI scheduling would put both on the same frame.
                boundary = math.nextafter((lower+1)/rate, math.inf)
                length = max(1/rate, length - (boundary-onset))
                onset = boundary
            if not processor.add_midi_note(pitch, velocity, onset, length):
                raise ValueError(f"{track_name}: could not schedule MIDI note {pitch}")
        return connect_voice(processor, glide, "_glide")

    def synthesize(track_name, part):
        key, instrument, notes, note_end = part
        if instrument["kind"] == "impulse_slot":
            audio = impulse.render(instrument, root, notes, seconds_per_beat, rate, crc32(key.encode()), render_limit)
            return playback(key, audio, audio.shape[1] / rate)
        if instrument["kind"] == "sfizz":
            controllers = instrument.get("midi_controllers")
            if not instrument.get("enabled", True) or not (notes or controllers):
                return playback(key, np.zeros((2, 1), dtype=np.float32))
            if render_limit is None:
                raise ValueError(f"{track_name}: sfizz requires an explicit render tail (--tail) or length (--frames)")
            if instrument.get("automation"):
                raise ValueError(f"{track_name}: sfizz plug-in automation is unsupported")
            try:
                audio = sfizz.render_performance(daw, key, instrument, root, notes, tempo, rate,
                                                 render_limit, sfizz_plugin)
            except (ValueError, OSError, RuntimeError) as error:
                raise ValueError(f"{track_name}: {error}") from error
            return playback(key, audio, note_end)
        release = instruments.instrument_tail(instrument, root, min(n[0] for n in notes), notes=notes) if notes else 0
        end = note_end + release
        oversampled = instrument["kind"] == "operator_fm" and instrument["controls"].get("opAntiAlias")
        automation = instrument.get("automation", {})
        pitch_lane = automation.get("opHostPitchBend")
        device_lanes = any(not key.startswith("opHost") for key in automation)
        if oversampled or pitch_lane is not None or device_lanes:
            factor = operator_oversample.FACTOR if oversampled else 1
            bend = operator_controllers.bend_events(pitch_lane, rate, tempo) if pitch_lane is not None else None
            block = operator_controllers.controller_block(bend[0]) if bend is not None else 128
            if device_lanes:
                block = math.gcd(block, 16)
            drift_controllers = {}
            for lane_name, points in automation.items():
                stride = operator_lane_stride(lane_name, rate)
                if stride:
                    knots = (math.ceil(p[0] * (60 * rate / tempo)) for p in points)
                    block = math.gcd(block, stride, *knots)
                elif instrument["kind"] == "drift" and lane_name in ("driftHostWheel", "driftHostPressure"):
                    events = operator_controllers.midi_controller_events(points, rate, tempo)
                    drift_controllers[lane_name] = events
                    block = 1 if lane_name == "driftHostPressure" else math.gcd(block, *events[0])
            internal_rate = factor * rate
            internal = daw.RenderEngine(internal_rate, factor * block)
            internal.set_bpm(tempo)
            graph_nodes = []
            instrument_source(track_name, part, release, internal, graph_nodes, internal_rate, bend, drift_controllers)
            base_frames = max(1, math.ceil((note_end + release)*rate)) + 128
            if render_limit is not None:
                base_frames = min(base_frames, math.ceil(render_limit * rate))
            # RenderEngine truncates duration to frames. A one-sample margin
            # protects frame counts whose seconds representation rounds down.
            internal_frames = base_frames * factor
            if not internal.load_graph(graph_nodes) or not internal.render((internal_frames+1)/internal_rate):
                raise RuntimeError(f"{track_name}: isolated instrument render failed")
            audio = internal.get_audio()[:, :internal_frames]
            if oversampled:
                audio = operator_oversample.decimate(audio)
            if audio.shape != (2, base_frames) or not np.isfinite(audio).all():
                raise ValueError(f"{track_name}: invalid isolated instrument audio")
            return playback(key, np.ascontiguousarray(audio, dtype=np.float32), end)
        return Signal(instrument_source(track_name, part, release, engine, graph, rate), end)

    def choked(key, signal, notes, cuts):
        # Cut even a one-shot sample which ignores MIDI note-off. Open again
        # at the next strike, leaving effects after the instrument ringing.
        events = sorted([(n[2], True) for n in notes] + [(cut, False) for cut in cuts])
        gate = np.zeros(math.ceil(signal.end * rate) + 1, dtype=np.float32)
        fade = rate * .001
        for i, (beat, opened) in enumerate(events):
            frame = math.ceil(beat * seconds_per_beat * rate)
            stop = math.ceil(events[i+1][0] * seconds_per_beat * rate) if i+1 < len(events) else len(gate)
            if opened:
                gate[frame:stop] = 1
            elif i and events[i-1][1]:
                ramp = gate[frame:min(stop, frame + round(fade))]
                ramp[:] = 1 - np.arange(len(ramp)) / fade
        control = playback(key + "-gate", np.stack((gate, gate)))
        return dsp(key + "-choke", "choke", [signal, control], {},
                   dsp_source="process(l,r,a,b) = l*a,r*b;")

    def play(track):
        key = track["id"]
        if key in children:
            rack = track["instrument"]
            inputs = []
            sends = {bus["id"]: [] for bus in rack["returns"]}
            for chain, notes, cuts in children[key]:
                signal = play(chain)
                if cuts:
                    signal = choked(chain["id"], signal, notes, cuts)
                signal = strip(chain, signal, notes[0][2])
                weight = racks.selector_gain(rack, chain)
                inputs.append((signal, weight))
                for bus, level in chain["sends"].items():
                    sends[bus].append((signal, weight * level))
            for bus in rack["returns"]:
                if routes := sends[bus["id"]]:
                    inputs.append((strip(bus, mix(bus["id"], routes)), 1))
            return mix(key, inputs)
        inputs = []
        for part in leaves.get(key, ()):
            name, patch, _, _ = part
            signal = synthesize(track["name"], part)
            if name != key and patch.get("pan"):
                signal = dsp(name + "-pan", "mixer", [signal], {"level": 1, "pan": patch["pan"]})
            inputs.append((signal, 1))
        return inputs[0][0] if len(inputs) == 1 else mix(key, inputs)

    for key in track_order(song):
        track, parts = schedules[key]
        if "audio_clips" in track:
            audio, end = audio_clips.track_audio(track["audio_clips"], root, rate, tempo)
            track_input, midi_start = playback(key, audio, end), 0
        else:
            track_input = play(track)
            midi_start = min((note[2] for _, _, notes, _ in parts for note in notes), default=0)
        strip(track, track_input, midi_start)

    bus_paths = []

    def bus_strip(track, source, routes):
        stages = [] if mix_stems is not None else None
        result = strip(track, source, shared=stages)
        if stages is not None:
            active = [(track, signal, gain) for track, signal, gain in routes if gain]
            stem_export.watch(*(signal for _, signal, _ in active))
            bus_paths.append((active, stages))
        return result

    # Sum in arrangement order even when sidechains change graph construction order.
    outputs = [(track, taps[track["id"], "PostMixerOut"]) for track in tracks]
    direct = [(track["id"], signal, 1) for track, signal in outputs if track["direct"]]
    main_inputs = [(signal, gain) for _, signal, gain in direct]
    for bus in returns:
        key = bus["id"]
        routes = []
        for track, signal in outputs:
            gain = track["sends"].get(key, 0)
            lane = track.get("send_automation", {}).get(key)
            if lane:
                signal = dsp(f'{track["id"]}-send-{key}', "send", [signal], {"level": gain}, {"level": lane})
                gain = 1
            routes.append((track["id"], signal, gain))
        bus_input = mix(key, [(signal, gain) for _, signal, gain in routes])
        if bus["direct"]:
            main_inputs.append((bus_strip(bus, bus_input, routes), 1))
    main_input = mix("sum", main_inputs or [(signal, 0) for _, signal in outputs])
    master = bus_strip(main_strip, main_input, direct)
    total_latency = max(s.latency for s in (master, *recorded.values()))
    if frames is None:
        end = max(music_end, master.end) if tail is None else music_end + tail
        frames = max(1, round(end * rate))
    for control, tuning in midi_controls:
        extra = frames + total_latency + 1 - tuning.shape[1]
        if extra > 0:
            control.set_data(np.pad(tuning, ((0, 0), (0, extra)), mode="edge"))
    if not engine.load_graph(graph):
        raise RuntimeError("DawDreamer could not load the arrangement graph")
    if not engine.render((frames + total_latency + 1) / rate):
        raise RuntimeError("DawDreamer render failed")
    audio = engine.get_audio()[:, master.latency:master.latency + frames]
    if audio.shape != (2, frames) or not np.isfinite(audio).all():
        raise ValueError("expected finite stereo output with the requested frame count")
    sf.write(output, audio.T, rate, format="WAV" if mix_stems is not None else None, subtype="FLOAT")
    if stems is not None:
        stem_dir = Path(stems)
        stem_dir.mkdir(parents=True, exist_ok=True)
        for track_id, mixer in recorded.items():
            start = mixer.latency
            stem = mixer.processor.get_audio()[:, start:start + frames]
            sf.write(stem_dir / (track_id + ".wav"), stem.T, rate, subtype="FLOAT")
    if bus_paths:
        exporter = stem_export.Attribution(track_ids, rate, host_block, tempo, frames + master.latency, make_effect)
        parts = exporter.split(bus_paths)
        stem_export.write(mix_stems, output, rate, frames, master.latency, roles, parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", default="render.wav")
    parser.add_argument("--stems", type=Path, help="write post-fader track, return and main WAVs")
    add_render_options(parser)
    args = parser.parse_args()
    try:
        render(load_json(ROOT.parent / "arrangement.json"), args.output,
               root=ROOT.parent, stems=args.stems, **render_options(args, {}))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
