"""Render the adjacent converted arrangement."""

import argparse
import math
from operator import index
from pathlib import Path
from typing import NamedTuple

import dawdreamer as daw
import numpy as np
import soundfile as sf

from . import ROOT, audio_clips, dsp_file, eq8_source, instruments, operator_controllers, operator_oversample, operator_voices, sfizz, shifter_midi
from . import mix_stems as stem_export
from .automation import automate, operator_lane_stride
from .cli import add_render_options, load_json, render_options
from .midi import UnboundedNoteEcho, apply_midi
from .routing import enabled_inserts, track_order
from .tails import effect_latency, effect_tail


class Signal(NamedTuple):
    processor: daw.ProcessorBase
    end: float  # Last audible time in seconds, before latency compensation.
    latency: int = 0  # Accumulated processor latency in project-rate frames.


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
    effects = [effect for strip in [*tracks, *returns, main_strip] for _, effect in enabled_inserts(strip)]
    # DawDreamer samples Faust control lanes at host-block boundaries. A
    # shorter block keeps moving filter cutoffs and delay times on their lane.
    automated_inserts = any(effect.get("automation") for effect in effects)
    host_block = 16 if automated_inserts else 128
    engine = daw.RenderEngine(rate, host_block)
    engine.set_bpm(tempo)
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

    def make_effect(host, name, kind, input_count, controls, automation, *, dsp_source=None):
        processor = host.make_faust_processor(name)
        processor.compile_flags = [*processor.compile_flags, "-I", str(ROOT)]
        if dsp_source is not None:
            processor.set_dsp_string(dsp_source)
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
        automate(processor, name, kind, params, automation, tempo=tempo, rate=rate, sample_rate=rate)
        return processor

    def dsp(name, kind, sources, controls, automation=None, added_latency=0, *, shared=None, detector=None):
        processor = make_effect(engine, name, kind, len(sources), controls, automation)
        output = connect(processor, sources, sources[0].end, added_latency)
        if shared is not None:
            stem_export.watch(*sources, output)
            shared.append(stem_export.Stage(kind, controls, automation, tuple(sources), output, detector))
        return output

    taps = {}
    midi_taps = {}
    midi_controls = []

    def strip(track, signal, midi_start=0, *, shared=None):
        key = track["id"]
        source = signal
        tail_seconds = 0.0
        for i, effect in enabled_inserts(track):
            inputs = [source]
            detector = effect.get("sidechain")
            if detector:
                inputs.append(taps[detector["track"], detector["tap"]])
            name = f"{key}-effect-{i}"
            if "midi_source" in effect:
                midi = effect["midi_source"]
                notes, bend = midi_taps[midi["track"], midi["tap"]]
                notes = [note for note in notes if note[2] >= midi_start]
                count = shifter_midi.buffer_frames(notes, bend, rate, tempo, midi["glide"])
                tuning = shifter_midi.tuning(notes, bend, rate, tempo, glide=midi["glide"],
                                             bend_range=midi["bend_range"], frames=count)
                control = playback(name + "-midi", tuning)
                midi_controls.append((control.processor, tuning))
                inputs.append(control)
            source = dsp(name, effect["kind"], inputs, effect["controls"],
                         effect.get("automation"), effect_latency(effect, rate),
                         shared=shared, detector=detector["track"] if detector else None)
            if estimate_tail:
                if detector and effect["controls"].get("listen") and effect["controls"].get("detector_mix", 1):
                    # Listen makes the detector audible, including its own tail.
                    tail_seconds = max(tail_seconds, inputs[1].end - signal.end)
                tail_seconds += effect_tail(effect, rate)
        source = source._replace(end=signal.end + tail_seconds)
        taps[key, "PostFxOut"] = source
        mixer = dsp(key + "-mixer", "mixer", [source], {"level": track["level"], "pan": track["pan"]},
                    track.get("automation"), shared=shared)
        if stems is not None:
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
    for track in tracks:
        key = track["id"]
        parts = []
        schedules[key] = track, parts
        if "audio_clips" in track:
            continue
        patch = track.get("instrument")
        enabled = patch is None or patch.get("enabled", True)
        post_fx = (key, "PostFxOut")
        notes = []
        bounded_echo = False
        sfizz_track = patch is not None and patch["kind"] == "sfizz"
        if enabled or post_fx in routed_midi:
            try:
                notes = apply_midi(track["notes"], track["midi"], tempo, end_beat=arrangement_end,
                                   include_release_velocity=sfizz_track)
            except UnboundedNoteEcho as error:
                if estimate_tail:
                    raise UnboundedNoteEcho(f"{track['name']}: {error}") from None
                bounded_echo = True
                stop = arrangement_end + tail / seconds_per_beat if tail is not None else frames / (rate * seconds_per_beat)
                notes = apply_midi(track["notes"], track["midi"], tempo, end_beat=arrangement_end,
                                   echo_end_beat=stop, include_release_velocity=sfizz_track)
        bend = track.get("midi_controllers", {}).get("bend")
        if (key, "PreFxOut") in routed_midi:
            midi_taps[key, "PreFxOut"] = apply_midi(track["notes"], [], tempo), bend
        if post_fx in routed_midi:
            midi_taps[post_fx] = [note[:4] for note in notes] if sfizz_track else notes, bend
        if patch is None:
            continue
        if not enabled:
            notes = []
        if "sample_layers" in patch:
            layers = ((f"{key}-layer-{i}", layer, active) for i, layer in enumerate(patch["sample_layers"])
                      if (active := instruments.layer_notes(layer, notes)))
        else:
            layers = [(key, patch, notes)]
        for name, part, active in layers:
            instruments.validate_instrument_notes(part, active, tempo)
            end = max((n[2] + n[3] for n in active), default=0) * seconds_per_beat
            parts.append((name, part, active, end))
            if not bounded_echo:
                music_end = max(music_end, end)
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

        if kind == "operator_fm" and not controls.get("opFilter") and not operator_voices.active_carriers(controls):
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
        slots = operator_voices.allocate(instrument, notes, tempo, sample_rate, release)
        glide = instruments.poly_glide_buffer(notes, tempo, sample_rate) if poly_glide else None
        if slots:
            limit_frames = None if render_limit is None else math.ceil(render_limit * sample_rate)

            def slot_buffers():
                for slot in slots:
                    buffer = operator_voices.control_buffer(slot, sample_rate, release, limit_frames)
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
        if instrument["kind"] == "sfizz":
            controllers = instrument.get("midi_controllers")
            if not instrument.get("enabled", True) or not (notes or controllers):
                return playback(key, np.zeros((2, 1), dtype=np.float32))
            if render_limit is None:
                raise ValueError(f"{track_name}: sfizz requires an explicit render tail (--tail) or length (--frames)")
            if instrument.get("automation"):
                raise ValueError(f"{track_name}: sfizz plug-in automation is unsupported")
            try:
                if controllers:
                    audio = sfizz.render_performance(daw, key, instrument, root, notes, tempo, rate,
                                                     render_limit, sfizz_plugin)
                    return playback(key, audio, note_end)
                processor = sfizz.make_instrument(engine, key, instrument, root, notes, tempo, rate,
                                                  host_block, sfizz_plugin)
            except (ValueError, OSError, RuntimeError) as error:
                raise ValueError(f"{track_name}: {error}") from error
            return connect(processor, end=note_end)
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

    for key in track_order(song):
        track, parts = schedules[key]
        if "audio_clips" in track:
            audio, end = audio_clips.track_audio(track["audio_clips"], root, rate, tempo)
            track_input, midi_start = playback(key, audio, end), 0
        else:
            inputs = []
            for part in parts:
                name, patch, _, _ = part
                signal = synthesize(track["name"], part)
                if name != key and patch.get("pan"):
                    signal = dsp(name + "-pan", "mixer", [signal], {"level": 1, "pan": patch["pan"]})
                inputs.append((signal, 1))
            track_input = inputs[0][0] if len(inputs) == 1 else mix(key, inputs)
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
