"""Attribute the authoritative arrangement render at its shared audio buses."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NamedTuple
import unicodedata

import dawdreamer as daw
import numpy as np
import soundfile as sf

from .automation import control_values

if TYPE_CHECKING:
    from .render import Signal


# A few low-level roundoff errors are expected when replaying a superposition
# through separate float32 Faust instances and serializing individual stems.
ATOL = 1e-5
RTOL = 2e-5
_DYNAMICS = {"compressor", "compressor_sidechain", "gate", "gate_sidechain"}


class Stage(NamedTuple):
    kind: str
    controls: dict
    automation: dict | None
    inputs: tuple[Signal, ...]  # program first, then fixed sidechains or MIDI controls
    output: Signal
    detector: str | None
    dsp_source: str | None
    frame_offset: int


class Parallel(NamedTuple):
    inputs: tuple[Signal]
    output: Signal
    branches: list


def watch(*signals):
    for signal in signals:
        signal.processor.record = True


def roles_for(track_ids, groups):
    if groups is None:
        groups = {}
    if not isinstance(groups, Mapping):
        raise ValueError("stem groups must be a track ID to role name object")
    if unknown := groups.keys() - set(track_ids):
        raise ValueError(f"unknown track IDs in stem groups: {', '.join(sorted(map(str, unknown)))}")
    roles = {}
    filenames = {}
    for track in track_ids:
        role = groups.get(track, track)
        if (not isinstance(role, str) or not role or role in (".", "..") or role != role.strip()
                or role.endswith(".") or any(c in '/\\:*?"<>|' or ord(c) < 32 for c in role)):
            raise ValueError(f"{track}: invalid stem role filename {role!r}")
        filename_key = unicodedata.normalize("NFC", role).casefold()
        if filenames.setdefault(filename_key, role) != role:
            raise ValueError(f"stem role filenames collide: {filenames[filename_key]!r} and {role!r}")
        roles.setdefault(role, []).append(track)
    return roles


def destination(directory, output, taps):
    path = Path(directory).resolve()
    mix = Path(output).resolve()
    tap_path = Path(taps).resolve() if taps is not None else None
    if mix.is_relative_to(path) or (tap_path is not None and (path.is_relative_to(tap_path) or tap_path.is_relative_to(path))):
        raise ValueError("mix-stem directory must be separate from the mix and diagnostic stems")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("mix-stem directory must be new or empty")
    return path


def _linear(stage):
    # Signal-independent coefficients can still vary with time or automation.
    kind, c, lanes, *_ = stage
    lanes = lanes or {}
    if kind in {"mixer", "chain_mixer", "send", "activator", "track_delay", "utility", "eq8", "eq8_os", "eq_three", "channel_eq", "reverb", "resonators", "erosion", "corpus", "cabinet"}:
        return True
    if kind == "delay":
        # Freeze and modulation can change the first-signal-dependent clock.
        return not any(c.get(k) or any(p[1] for p in lanes.get(k, ())) for k in ("freeze", "time_amount"))
    if kind in {"filter_delay", "filter_delay_multi"}:
        return not any(k.startswith(("milliseconds", "sync_division", "sync_offset")) for k in lanes)
    if kind == "chorus_ensemble":
        return not any(c.get(k) or k in lanes for k in ("restart_on_signal", "feedback", "warmth"))
    return False


def _shift(audio, delay):
    if not delay:
        return audio
    aligned = np.zeros_like(audio)
    if delay < audio.shape[1]:
        aligned[:, delay:] = audio[:, :-delay]
    return aligned


def _add(parts, track, audio):
    if track in parts:
        parts[track] = np.add(parts[track], audio, dtype=np.float64)
    else:
        parts[track] = audio


def _total(blocks, shape):
    total = np.zeros(shape, dtype=np.float64)
    for block in blocks:
        total += block
    return total


def _matches(actual, reference):
    return np.allclose(actual, reference, atol=ATOL, rtol=RTOL)


def _check(actual, reference, label):
    if not _matches(actual, reference):
        error = np.max(np.abs(actual - reference))
        raise ValueError(f"{label}: mix stems do not reconstruct the render (max error {error:.6g})")


class Attribution:
    def __init__(self, tracks, rate, block, tempo, span, make_effect):
        self.tracks = tracks
        self.rate = rate
        self.block = block
        self.tempo = tempo
        self.span = span
        self.make_effect = make_effect

    def split(self, buses):
        # Reuse the source contributions at each shared tap. A group can
        # feed another group, a send and a monitored input simultaneously.
        self.taps = dict.fromkeys(signal.processor.get_name() for routes, _ in buses for _, signal, _ in routes)
        for routes, stages in buses:
            entry = stages[0].inputs[0]
            parts = self._routes(routes, entry.latency)
            owners = [track for track in self.tracks if track in parts]
            if not owners:
                owners = [track for track, _, _ in routes if track in self.tracks]
            parts = self._strip(parts, owners, stages)
        return parts

    def _audio(self, processor):
        audio = processor.get_audio()[:, :self.span]
        if audio.shape != (2, self.span) or not np.isfinite(audio).all():
            raise ValueError(f"{processor.get_name()}: expected finite stereo mix-stem input")
        return audio

    def _aligned(self, signal, latency):
        return _shift(self._audio(signal.processor), latency - signal.latency)

    def _routes(self, routes, latency):
        parts = {}
        for track, source, gain in routes:
            inputs = self.taps.get(source.processor.get_name())
            if inputs is None:
                inputs = {track: self._audio(source.processor)}
            for owner, audio in inputs.items():
                if np.any(audio):
                    _add(parts, owner, _shift(audio, latency - source.latency) * np.float32(gain))
        return parts

    def _replay(self, stage, latency, zero, *, fixed_gain=False):
        host = daw.RenderEngine(self.rate, self.block)
        host.set_bpm(self.tempo)
        program = host.make_playback_processor("program", zero)
        nodes = [(program, [])]
        sidechain = len(stage.inputs) > 1
        dsp_source = stage.dsp_source
        if stage.kind in _DYNAMICS:
            # Replay dynamics against the aligned full program and optional external key.
            dynamics = f"dyn.{stage.kind.removesuffix('_sidechain')}"
            process = f"process = {dynamics};" if not sidechain else (
                f"process(l,r,pl,pr,kl,kr) = {dynamics}(l,r,dyn.externalKey(pl,kl),dyn.externalKey(pr,kr));"
            )
            dsp_source = f'dyn = library("dynamics.lib"); {process}'
        elif fixed_gain:
            function = "replayOS" if stage.kind.endswith("_os") else "replay"
            library = stage.kind.partition("_")[0]
            call = f"dyn.{function}"
            process = (f"process = {call};" if sidechain
                       else f"process(l,r,pl,pr) = {call}(l,r,pl,pr,0,0);")
            dsp_source = f'dyn = library("{library}.lib"); {process}'
        fixed = stage.inputs if fixed_gain or stage.kind in _DYNAMICS else stage.inputs[1:]
        for i, source in enumerate(fixed):
            nodes.append((host.make_playback_processor(f"control-{i}", self._aligned(source, latency)), []))
        effect = self.make_effect(host, stage.output.processor.get_name(), stage.kind, len(nodes),
                                  stage.controls, stage.automation, dsp_source=dsp_source, frame_offset=stage.frame_offset)
        nodes.append((effect, [p.get_name() for p, _ in nodes]))
        if not host.load_graph(nodes):
            raise RuntimeError(f"{effect.get_name()}: could not load mix-stem replay")

        def evaluate(audio):
            program.set_data(np.ascontiguousarray(audio, dtype=np.float32))
            # DawDreamer resets the Faust state and automation clock on render.
            if not host.render((self.span + 1) / self.rate):
                raise RuntimeError(f"{effect.get_name()}: mix-stem replay failed")
            return self._audio(effect)

        return evaluate

    def _strip(self, parts, owners, stages):
        entry = stages[0].inputs[0].processor
        reference = self._audio(entry)
        _check(_total(parts.values(), reference.shape), reference, entry.get_name())
        if entry.get_name() in self.taps:
            self.taps[entry.get_name()] = parts
        for stage in stages:
            parts = self._partition(stage, parts, owners)
            name = stage.output.processor.get_name()
            if name in self.taps:
                self.taps[name] = parts
        return parts

    def _partition(self, stage, parts, owners):
        reference = self._audio(stage.output.processor)
        label = stage.output.processor.get_name()
        if isinstance(stage, Parallel):
            result = {}
            for stages, gain in stage.branches:
                delay = stage.output.latency - stages[-1].output.latency
                for track, audio in self._strip(parts, owners, stages).items():
                    _add(result, track, _shift(audio, delay) * np.float32(gain))
            _check(_total(result.values(), reference.shape), reference, label)
            return result
        latency = max(signal.latency for signal in stage.inputs)
        delay = latency - stage.inputs[0].latency
        parts = {track: shifted for track, audio in parts.items() if np.any(shifted := _shift(audio, delay))}
        monitor = stage.detector if any(control_values(stage.controls, stage.automation, "listen")) else None
        if len(parts) == 1 and not monitor:
            return {next(iter(parts)): reference}

        clip_lane = (stage.automation or {}).get("soft_clip")
        clip_active = any(point[1] for point in clip_lane) if clip_lane else stage.controls.get("soft_clip")
        fixed_gain = stage.kind.startswith("multiband") or (stage.kind.startswith("glue") and not clip_active)
        separable = stage.kind in _DYNAMICS or fixed_gain or _linear(stage)
        result, order, baseline = {}, [], reference
        if parts:
            zero = np.zeros_like(reference)
            replay = self._replay(stage, latency, zero, fixed_gain=fixed_gain)
            baseline = None
            if separable:
                if monitor:
                    baseline = replay(zero)
                    separated = {track: replay(audio).astype(np.float64) - baseline for track, audio in parts.items()}
                    _add(separated, monitor, baseline)
                else:
                    separated = {track: replay(audio) for track, audio in parts.items()}
                if _matches(_total(separated.values(), reference.shape), reference):
                    return separated
                # Separate float32 passes can lose precision when tracks nearly cancel.
            order = [track for track in self.tracks if track in parts]
            if baseline is None:
                baseline = replay(zero)
            _check(replay(self._aligned(stage.inputs[0], latency)), reference, label + " full replay")
            for sequence in (order, order[::-1]):
                running = np.zeros(reference.shape, dtype=np.float64)
                previous = baseline
                for i, track in enumerate(sequence, 1):
                    running += parts[track]
                    # Use the actual graph output for the final prefix, not a reassociated sum.
                    current = reference if i == len(sequence) else replay(running)
                    _add(result, track, (current.astype(np.float64) - previous) * .5)
                    previous = current
        if np.any(baseline):
            # A sidechain's audible Listen output belongs to the detector track.
            # A device's own startup signal is shared by its active or routed inputs.
            recipients = (monitor,) if monitor else order or owners
            if not recipients:
                raise ValueError(f"{label}: zero-input audio has no routed track owner")
            share = baseline.astype(np.float64) / len(recipients)
            for track in recipients:
                _add(result, track, share)
        _check(_total(result.values(), reference.shape), reference, label)
        return result


def write(directory, output, rate, frames, latency, roles, parts):
    """Check the final serialized float WAVs before exposing the stem files."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        destination = Path(temp)
        total = np.zeros((frames, 2), dtype=np.float64)
        window = slice(latency, latency + frames)
        for role, tracks in roles.items():
            blocks = (parts[track][:, window].T for track in tracks if track in parts)
            path = destination / (role + ".wav")
            sf.write(path, _total(blocks, total.shape), rate, format="WAV", subtype="FLOAT")
            total += _read_wave(path, rate, frames)
        _check(total, _read_wave(output, rate, frames), "written mix WAV")
        for path in destination.iterdir():
            path.rename(directory / path.name)


def _read_wave(path, rate, frames):
    with sf.SoundFile(path) as wave:
        if (wave.format, wave.subtype, wave.samplerate, wave.frames, wave.channels) != ("WAV", "FLOAT", rate, frames, 2):
            raise ValueError(f"{path}: expected stereo float WAV at {rate} Hz and {frames} frames")
        audio = wave.read(dtype="float32")
    if audio.shape != (frames, 2) or not np.isfinite(audio).all():
        raise ValueError(f"{path}: incomplete or nonfinite audio")
    return audio
