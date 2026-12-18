"""Render the adjacent converted arrangement."""

import argparse
import math
from functools import partial
from pathlib import Path
from typing import NamedTuple
from zlib import crc32

import dawdreamer as daw
import numpy as np
import soundfile as sf

from . import (ROOT, audio_clips, cabinet, dsp_file, eq8_source, impulse, instruments, macros, midi_sidechain, modulators,
               noise_stream, operator_controllers, operator_oversample, physical, racks, sampler, sfizz, voice_schedule)
from . import mix_stems as stem_export
from .parameters import EXTERNAL_BYPASS, SAMPLED_KNOBS
from .automation import (
    LATENCY_ALIGNED_AUTOMATION, activator_curve, automate, control_values, controller_curve, effect_automation_block,
    mixer_controls, mixer_has_gain, operator_updates, selector_curves,
)
from .cli import add_render_options, load_json, render_options, render_settings
from .midi import UnboundedNoteEcho, apply_midi
from .resonators_source import tuned_source
from .routing import enabled_inserts, routing_plan
from .tails import effect_latency, effect_tail


class Signal(NamedTuple):
    processor: daw.ProcessorBase
    end: float  # Last audible time in seconds, before latency compensation.
    latency: int = 0  # Accumulated processor latency in project-rate frames.


def stereo_delay(frames):
    if frames <= 0:
        return "process = _,_;"
    return f'import("stdfaust.lib"); process = par(ch, 2, de.delay({frames}, {frames}));'


def delay_frames(track, rate):
    frames = round(track.get("delay_samples", 0) + track.get("delay_ms", 0)*rate/1000)
    if abs(frames) > rate:
        raise ValueError(f'{track["name"]}: track delay exceeds one second')
    return frames


def clip_and_note_ranges(track, parts):
    if "audio_clips" in track:
        return [(clip["start"], clip["end"]) for clip in track["audio_clips"]]
    return [(note[2], note[2] + note[3]) for _, _, notes, _ in parts for note in notes]


def activity_starts(schedules, plan, frames_per_beat):
    # A bus hears the union of routed clips and notes, even inside silent source PCM.
    ranges = {}
    for bus, inputs in plan:
        key = bus["id"]
        if inputs is None:
            ranges[key] = clip_and_note_ranges(bus, schedules.get(key, ()))
        else:
            ranges[key] = []
            for source, tap, gain, lane in inputs:
                if tap in ("PostMixerOut", "PostFader") and not mixer_has_gain(
                        source["level"], source.get("automation", {}).get("level")):
                    continue
                if mixer_has_gain(gain, lane):
                    ranges[key].extend(ranges[source["id"]])
        starts, stop = [], -1
        for start, end in sorted(ranges[key]):
            begin, finish = (audio_clips.timeline_frame(beat, frames_per_beat) for beat in (start, end))
            if finish <= begin:
                continue
            if begin > stop:
                starts.append(begin / frames_per_beat)
            stop = max(stop, finish)
        if starts:
            for strip in racks.strips(bus, audio_only=True):
                yield strip["id"], starts


def _bypass(source, latency, inputs):
    """Blend with the aligned program input. Detector inputs feed only the effect."""
    args = ",".join(f"x{i}" for i in range(2*inputs))
    return f'''
        import("stdfaust.lib");
        fx = environment {{ {source} }};
        bypass = library("effect_bypass.lib");
        wet = bypass.wetMix(checkbox("active"),{latency});
        blend(dry,processed) = (1-wet)*(dry@{latency}) + wet*processed;
        process({args}) = x0,x1,fx.process({args}) : _,ro.cross(2),_ : blend,blend;
    '''


def make_effect(host, name, kind, input_count, controls, automation, *, rate, tempo, dsp_source=None, frame_offset=0):
    processor = host.make_faust_processor(name)
    processor.compile_flags = [*processor.compile_flags, "-I", str(ROOT)]
    lanes = automation or {}
    specialized = controls if kind == "corpus" else ()
    if dsp_source is None and kind == "cabinet":
        controls = cabinet.configure(processor, controls, automation, rate)
    else:
        bypass = "active" in lanes and kind in EXTERNAL_BYPASS
        if bypass:
            latency = effect_latency(dict(kind=kind, controls=controls), rate)
        if dsp_source is None:
            if kind == "corpus":
                dsp_source = physical.corpus_source(controls, automation, midi=input_count == 2)
                controls = {}
            elif kind in ("auto_filter", "auto_filter_sidechain") and lanes.keys() & {"rate", "spin"}:
                dsp_source = f'fx = library("{kind}.dsp"); process = fx.moving;'
            elif kind == "delay" and not controls.get("time_amount") and "time_amount" not in lanes:
                # A stationary tap or a hard Jump needs no transport or crossfade model.
                moving = any(k.startswith(("seconds", "sync_")) for k in lanes)
                if (not moving or controls.get("transition") == 2) and "transition" not in lanes:
                    dsp_source = 'delay = library("delay.dsp"); process = delay.direct;'
                    controls = {k: v for k, v in controls.items() if k not in ("time_amount", "transition")}
            elif kind in ("eq8", "eq8_os"):
                dsp_source, controls = eq8_source.cascade(kind, controls, lanes)
            if dsp_source is None:
                dsp_kind = "mixer" if kind in ("send", "chain_mixer") else kind
                if bypass:
                    dsp_source = dsp_file(dsp_kind).read_text()
                else:
                    processor.set_dsp(str(dsp_file(dsp_kind)))
        if dsp_source is not None:
            processor.set_dsp_string(_bypass(dsp_source, latency, input_count) if bypass else dsp_source)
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
             frame_offset=frame_offset, output_offset=output_offset, specialized=specialized)
    return processor


def render(song, output, rate, tail=None, root=ROOT, stems=None, *,
           frames=None, start_beat=0, end_beat=None, mix_stems=None, stem_groups=None, sfizz_plugin=None,
           _capture=None):
    """Run from beat zero to preserve state, then trim every output to the requested range."""
    settings = render_settings(rate, tail, frames, start_beat, end_beat)
    tempo = song["tempo"]
    effect_factory = partial(make_effect, rate=rate, tempo=tempo)
    seconds_per_beat = 60 / tempo
    per_beat = 60 * rate / tempo
    offset = audio_clips.timeline_frame(start_beat, per_beat)
    if end_beat is not None:
        frames = audio_clips.timeline_frame(end_beat, per_beat)
        if frames <= offset:
            raise ValueError("render range contains no samples")
    elif frames is not None:
        frames = offset + settings["frames"]
    if stem_groups is not None and mix_stems is None:
        raise ValueError("stem groups require a mix-stem directory")
    if _capture is None:
        horizon = frames or max(1, round((song["end"]*seconds_per_beat + (tail or 0))*rate))

        def capture(arrangement):
            return render(arrangement, None, rate, root=root, frames=horizon, sfizz_plugin=sfizz_plugin,
                          _capture={})

        song = modulators.prepare(song, rate, horizon, capture)
    song = macros.prepare(song)
    tracks, returns, main_strip = song["tracks"], song["returns"], song["main"]
    if mix_stems is not None:
        track_ids = [track["id"] for track in tracks]
        roles = stem_export.roles_for(track_ids, stem_groups)
        mix_stems = stem_export.destination(mix_stems, output, stems)
    estimate_tail = tail is None and frames is None
    # Copy inserts before adding clock lanes for this render.
    mixers = list(racks.strips(*tracks, *returns, main_strip))
    inserts = {strip["id"]: [(i, fx.copy()) for i, fx in enabled_inserts(strip)]
               for strip in mixers}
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
                delay.set_dsp_string(stereo_delay(frames))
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

    def dsp(name, kind, sources, controls, automation=None, added_latency=0, *,
            shared=None, detector=None, dsp_source=None):
        frame_offset = max(signal.latency for signal in sources) if kind in LATENCY_ALIGNED_AUTOMATION else 0
        processor = effect_factory(engine, name, kind, len(sources), controls, automation,
                                   dsp_source=dsp_source, frame_offset=frame_offset)
        output = connect(processor, sources, sources[0].end, added_latency)
        if shared is not None:
            stem_export.watch(*sources, output)
            shared.append(stem_export.Stage(kind, controls, automation, tuple(sources), output, detector, dsp_source,
                                             frame_offset))
        return output

    output_ids = {strip["id"] for strip in (*tracks, *returns, main_strip)}
    taps = {}
    midi_taps = {}
    held_controls = []

    def held_control(name, data):
        control = playback(name, data)
        held_controls.append((control.processor, data))
        return control

    def gate_signal(name, source, gain, stages=None, *, hold=True):
        data = np.stack((gain, gain))
        control = (held_control if hold else playback)(name + "-gain", data)
        return dsp(name, "activator", [source, control], {}, shared=stages,
                   dsp_source="process(l,r,a,b) = l*a,r*b;")

    def activate(name, source, points, stages, *, send=False):
        # Track activators slew over 75 samples. Sends read the gain before
        # the current sample's increment, the direct path reads it after.
        beats, values = np.asarray(points, dtype=float).T
        events = np.ceil(beats * seconds_per_beat * rate).astype(int)
        gate = controller_curve((events, values), 75, initial=values[0], immediate=not send)
        return gate_signal(name + "-activate", source, gate, stages)

    def strip(track, source, midi_start=0, *, shared=None, rack=None):
        key = track["id"]
        output_gain = None
        if rack and "selector_lane" in rack and "selector" in track:
            input_gain, output_gain = selector_curves(rack, track["selector"], rate, tempo)
            if input_gain is not None:
                source = gate_signal(key + "-input", source, input_gain, shared)
        taps[key, "PreFxOut"] = source
        if _capture is not None:
            followers = [m for m in track.get("modulators", ()) if m["name"] == "Envelope Follower"]
        for i, effect in inserts[key]:
            if _capture is not None:
                for mod in followers:
                    if mod["index"] <= i:
                        _capture.setdefault(mod["id"], source)
            name = f"{key}-effect-{i}"
            if effect["kind"] == "audio_rack":
                paths, branches = [], []
                for chain in effect["chains"]:
                    gain = racks.selector_gain(effect, chain)
                    if not gain:
                        continue
                    stages = [] if shared is not None else None
                    paths.append((strip(chain, source, midi_start, shared=stages, rack=effect), gain))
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
                controls = controls | {"stream": noise_stream(name)}
            if "midi_source" in effect:
                midi = effect["midi_source"]
                notes, bend = midi_taps[midi["track"], midi["tap"]]
                notes = [note for note in notes if note[2] >= midi_start]
                tuning = midi_sidechain.tuning(effect["kind"], midi, notes, bend, rate, tempo)
                inputs.append(held_control(name + "-midi", tuning))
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
        if _capture is not None:
            for mod in followers:
                _capture.setdefault(mod["id"], source)
        taps[key, "PostFxOut"] = source
        delay = delay_frames(track, rate)
        if delay:
            # Negative offsets are lookahead. Align the other paths to this
            # one and trim the common latency at the output.
            source = dsp(key + "-delay", "track_delay", [source], {}, added_latency=max(0, -delay),
                         shared=shared, dsp_source=stereo_delay(delay))
            source = source._replace(end=max(0, source.end + delay/rate))
        taps[key, "PreFader"] = source
        controls = mixer_controls(track["pan"], track["level"], track.get("split_pan"))
        kind = "chain_mixer" if rack else "mixer"
        mixer = dsp(key + "-mixer", kind, [source], controls, track.get("automation"), shared=shared)
        taps[key, "PostFader"] = mixer
        if points := track.get("speaker"):
            mixer = activate(key, mixer, points, shared)
        if "activator" in track:
            gain = activator_curve(track, rate, tempo)
            mixer = gate_signal(key + "-activator", mixer, gain, shared)
        if stems is not None and key in output_ids:
            mixer.processor.record = True
            recorded[key] = mixer
        taps[key, "PostMixerOut"] = mixer
        if output_gain is not None:
            return gate_signal(key + "-output", mixer, output_gain, shared)
        return mixer

    midi_sources = (effect["midi_source"] for effect in effects if "midi_source" in effect)
    routed_midi = {(source["track"], source["tap"]) for source in midi_sources}
    schedules = {}
    clip_end = max((clip["end"] for track in tracks for clip in track.get("audio_clips", [])), default=0)
    arrangement_end = max(song["end"], clip_end)
    music_end = arrangement_end * seconds_per_beat
    children = {}

    def schedule(track, notes, echo_end):
        key, patch = track["id"], track["instrument"]
        if "chains" in patch:
            routed = list(racks.branches(patch, notes, tempo, arrangement_end, echo_end, rate=rate))
            children[key] = routed
            return [part for chain, selected, _ in routed for part in schedule(chain, selected, echo_end)]
        if "sample_layers" in patch and patch["kind"] != "sampler":
            layers = ((f"{key}-layer-{i}", layer, active) for i, layer in enumerate(patch["sample_layers"])
                      if (active := instruments.layer_notes(layer, notes)))
        else:
            layers = [(key, patch, notes)]
        parts = []
        for name, part, active in layers:
            if part is not patch and "automation" in patch:
                part = dict(part, automation=patch["automation"])
            instruments.validate_instrument_notes(part, active, tempo)
            end = max((n[2] + n[3] for n in active), default=0) * seconds_per_beat
            parts.append((name, part, active, end))
        schedules[key] = parts
        return parts

    for track in tracks:
        key = track["id"]
        if track.get("bus") or "audio_clips" in track:
            continue
        patch = track.get("instrument")
        enabled = patch is None or patch.get("enabled", True)
        post_fx = (key, "PostFxOut")
        notes = []
        echo_end = None
        while True:
            try:
                if enabled or post_fx in routed_midi:
                    notes = racks.post_fx(track, track["notes"], tempo, arrangement_end, echo_end, rate=rate)
                parts = schedule(track, notes if enabled else [], echo_end) if patch else []
                break
            except UnboundedNoteEcho as error:
                if estimate_tail or echo_end is not None:
                    raise UnboundedNoteEcho(f"{track['name']}: {error}") from None
                echo_end = arrangement_end + tail / seconds_per_beat if tail is not None else frames / (rate * seconds_per_beat)
        schedules[key] = parts
        bend = track.get("midi_controllers", {}).get("bend")
        if (key, "PreFxOut") in routed_midi:
            midi_taps[key, "PreFxOut"] = apply_midi(track["notes"], [], tempo), bend
        if post_fx in routed_midi:
            midi_taps[post_fx] = [note[:4] for note in notes], bend
        if echo_end is None:
            music_end = max(music_end, max((part[3] for part in parts), default=0))
    plan = routing_plan(song)
    # Start local clocks at the first scheduled input. Only Erosion restarts
    # at each gap, since a delay can still be playing the preceding clip.
    clocked = {"echo", "grain_delay", "multiband", "multiband_sc", "erosion"}
    if any(effect["kind"] in clocked for effect in effects):
        activity = dict(activity_starts(schedules, plan, rate * seconds_per_beat))
        for key, starts in activity.items():
            for _, effect in inserts[key]:
                if effect["kind"] not in clocked:
                    continue
                if effect["kind"] == "erosion":
                    events = [t for t in starts if t > 0]
                    if not events:
                        continue
                    clock = [[0, 0]] + [[t, i % 2] for i, t in enumerate(events, 1)]
                else:
                    first = starts[0]
                    if "sidechain" in effect:
                        detector = effect["sidechain"]["track"]
                        first = min(first, activity.get(detector, starts)[0])
                    if first <= 0:
                        continue
                    clock = [[0, 1], [first, 0]]
                effect["automation"] = dict(effect.get("automation", {}), clock_reset=clock)
    host_block = effect_automation_block(effects, tempo, rate, mixers)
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
        latency_bound += sum(max(0, -delay_frames(t, rate)) for t in (*tracks, *returns, main_strip))
        render_limit = (output_frames + latency_bound + 128) / rate

    def instrument_source(track_name, part, release, host, nodes, sample_rate, bend=None, drift_controllers=None):
        key, instrument, notes, note_end = part
        kind = instrument["kind"]
        first_note = min((n[2] for n in notes), default=0.)
        if kind in physical.STRIKE_CONTROLLERS:
            notes = physical.strike_notes(notes, sample_rate, tempo, instrument)
        if kind in physical.SYNTHS and not instrument.get("mono_schedule"):
            # Never allocate more independent synth voices than note attacks.
            instrument = dict(instrument, voices=min(instrument["voices"], max(1, len(notes))))
        controls = instrument["controls"]
        lanes = instrument.get("automation", {})
        clock = None
        if kind == "drift" and notes and (controls.get("driftDepth") or controls.get("lfoShape") in (5, 6)):
            clock = np.arange(math.ceil((note_end + release)*sample_rate) + 1, dtype=np.float32)/sample_rate

        def voice(name, **options):
            patch = dict(instrument, **options) if options else instrument
            processor = instruments.make_instrument(host, name, patch, root, sample_rate, neutral_unrouted_hosts=True)
            if lanes or clock is not None:
                params = {p["label"]: p for p in processor.get_parameters_description()}
                automate(processor, track_name, kind, params, lanes,
                         tempo=tempo, rate=rate, sample_rate=sample_rate, bend=bend,
                         drift_controllers=drift_controllers, first_note=first_note,
                         specialized=controls if kind in physical.SYNTHS or kind == "operator_fm" else ())
                if clock is not None and not processor.set_automation(params["driftClock"]["name"], clock):
                    raise ValueError(f"{track_name}: could not schedule Drift note variation")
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
        if instrument["kind"] == "sampler":
            audio = sampler.render(instrument, root, notes, seconds_per_beat, rate, render_limit)
            return playback(key, audio, audio.shape[1] / rate)
        if instrument["kind"] == "impulse_slot":
            audio = impulse.render(instrument, root, notes, seconds_per_beat, rate, crc32(key.encode()), render_limit)
            return playback(key, audio, audio.shape[1] / rate)
        if instrument["kind"] == "sfizz":
            controllers = instrument.get("midi_controllers")
            if not instrument.get("enabled", True) or not (notes or controllers):
                return playback(key, np.zeros((2, 1), dtype=np.float32))
            if render_limit is None:
                raise ValueError(f"{track_name}: sfizz requires an explicit render tail (--tail), length (--frames) "
                                 "or end beat (--end-beat)")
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
                updates = operator_updates(lane_name, points, rate, tempo)
                if (instrument["kind"], lane_name) in SAMPLED_KNOBS:
                    block = 1  # Latch the current value on the exact note frame.
                elif updates is not None:
                    block = math.gcd(block, *updates)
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
        return gate_signal(key + "-choke", signal, gate, hold=False)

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
                signal = strip(chain, signal, notes[0][2], rack=rack)
                weight = racks.selector_gain(rack, chain)
                inputs.append((signal, weight))
                for bus, level in chain["sends"].items():
                    sends[bus].append((signal, weight * level))
            for bus in rack["returns"]:
                if routes := sends[bus["id"]]:
                    inputs.append((strip(bus, mix(bus["id"], routes), rack=rack), 1))
            return mix(key, inputs)
        inputs = []
        for part in schedules[key]:
            name, patch, _, _ = part
            signal = synthesize(track["name"], part)
            if name != key and patch.get("pan"):
                signal = dsp(name + "-pan", "mixer", [signal], mixer_controls(patch["pan"]))
            inputs.append((signal, 1))
        return inputs[0][0] if len(inputs) == 1 else mix(key, inputs)

    bus_paths = []

    def route_input(target, route):
        track, tap, gain, lane = route
        key = track["id"]
        source = taps[key, tap]
        if tap not in ("PreFader", "PostFader") or not (gain or lane):
            return key, source, gain
        # A send from a shared bus needs the same attribution as its inserts.
        stages = [] if mix_stems is not None and track.get("bus") else None
        name = f"{key}-send-{target}"
        signal = source
        if points := track.get("speaker"):
            signal = activate(name, signal, points, stages, send=True)
        if lane:
            signal = dsp(name, "send", [signal], {"level": gain}, {"level": lane}, shared=stages)
            gain = 1
        if stages:
            bus_paths.append(([(key, source, 1)], stages))
        return key, signal, gain

    for track, inputs in plan:
        key = track["id"]
        if inputs is not None:
            routes = [route_input(key, route) for route in inputs]
            source = mix(key + "-sum", [(signal, gain) for _, signal, gain in routes])
            stages = [] if mix_stems is not None else None
            strip(track, source, shared=stages)
            if stages is not None:
                active = [route for route in routes if route[2]]
                stem_export.watch(*(signal for _, signal, _ in active))
                bus_paths.append((active, stages))
        elif "audio_clips" in track:
            audio, end = audio_clips.track_audio(track["audio_clips"], root, rate, tempo)
            strip(track, playback(key, audio, end))
        else:
            start = min((note[2] for _, _, notes, _ in schedules[key] for note in notes), default=0)
            strip(track, play(track), start)

    master = taps[main_strip["id"], "PostMixerOut"]
    total_latency = max(s.latency for s in (master, *recorded.values()))
    if _capture is not None:
        # Resolve external detectors after all strips exist, even when the
        # detector track is muted, unrouted or later in Arrangement order.
        for mixer in mixers:
            for mod in mixer.get("modulators", ()):
                if route := mod.get("sidechain"):
                    tap = route["track"], route["tap"]
                    _capture[tap] = taps[tap]
        for signal in _capture.values():
            signal.processor.record = True
            total_latency = max(total_latency, signal.latency)
    if frames is None:
        end = max(music_end, master.end) if tail is None else music_end + tail
        frames = max(1, round(end * rate))
    if offset >= frames:
        raise ValueError("start beat is beyond the render end")
    render_frames = frames + total_latency + 1
    for control, tuning in held_controls:
        extra = render_frames - tuning.shape[1]
        if extra > 0:
            control.set_data(np.pad(tuning, ((0, 0), (0, extra)), mode="edge"))
    if not engine.load_graph(graph):
        raise RuntimeError("DawDreamer could not load the arrangement graph")
    if not engine.render(render_frames / rate):
        raise RuntimeError("DawDreamer render failed")

    if _capture is not None:
        return {key: signal.processor.get_audio()[:, signal.latency:signal.latency + frames]
                for key, signal in _capture.items()}

    def write(path, samples, latency, format=None):
        window = samples[:, latency + offset:latency + frames]
        if window.shape != (2, frames - offset) or not np.isfinite(window).all():
            raise ValueError("expected finite stereo output with the requested frame count")
        sf.write(path, window.T, rate, format=format, subtype="FLOAT")

    write(output, engine.get_audio(), master.latency, "WAV" if mix_stems is not None else None)
    if stems is not None:
        stem_dir = Path(stems)
        stem_dir.mkdir(parents=True, exist_ok=True)
        for track_id, mixer in recorded.items():
            write(stem_dir / (track_id + ".wav"), mixer.processor.get_audio(), mixer.latency)
    if bus_paths:
        exporter = stem_export.Attribution(track_ids, rate, host_block, tempo, frames + master.latency, effect_factory)
        parts = exporter.split(bus_paths)
        stem_export.write(mix_stems, output, rate, frames - offset, master.latency + offset, roles, parts)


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
