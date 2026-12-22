"""Restore and schedule the pinned stereo sfizz VST3 through DawDreamer."""

import base64
from collections import Counter
import math
import os
from pathlib import Path
import plistlib
import struct
import tempfile

from .performance import controller_block, controller_points
from .sfizz_state import MAX_COMPONENT_BYTES, RELEASE, STATE_FORMAT, parse_component, repath_component, vst3_preset
from .sfz_files import resolve_binding, sfz_dependencies

# 120–127 are channel-mode messages, not clip expression controls.
_CONTROLLER_PREFIXES = {"channel_pressure": b"\xd0", **{f"cc{cc}": bytes((0xb0, cc)) for cc in range(120)}}


def project_component(patch, root):
    """Check declared dependencies and restore local paths to the component."""
    state = patch.get("state")
    if (not isinstance(state, dict) or state.get("format") != STATE_FORMAT
            or type(state.get("version")) is not int or not isinstance(state.get("data"), str)
            or len(state["data"]) > 4 * ((MAX_COMPONENT_BYTES + 2) // 3)):
        raise ValueError("unsupported sfizz component state descriptor")
    try:
        data = base64.b64decode(state["data"], validate=True)
    except ValueError as error:
        raise ValueError("invalid base64 in sfizz component state") from error
    parsed = parse_component(data)
    if parsed.version != state["version"] or parsed.sfz_path or parsed.scala_path:
        raise ValueError("sfizz component state must have matching version and empty paths")
    sfz = resolve_binding(root, patch.get("sfz"), ".sfz")
    bindings = patch.get("sfz_dependencies", {})
    if not isinstance(bindings, dict):
        raise ValueError("invalid sfizz dependency bindings")
    declared = {key: resolve_binding(root, binding) for key, binding in bindings.items()}
    asset_root = os.path.commonpath([sfz.parent, *(file.parent for file in declared.values())])
    if sfz_dependencies(sfz, asset_root) != declared:
        raise ValueError("sfizz dependency bindings do not match the map's relative file layout")
    scala = resolve_binding(root, patch["tuning_file"], ".scl") if "tuning_file" in patch else ""
    return repath_component(data, sfz, scala)


def _vlq(value):
    if not 0 <= value < 1 << 28:
        raise ValueError("sfizz MIDI has an unrepresentable gap")
    result = [value & 127]
    while value := value >> 7:
        result.append(128 | (value & 127))
    return bytes(reversed(result))


def controller_events(lanes, tempo, rate):
    """Resolve SFZ clip automation to (frame, MIDI message) pairs."""
    scale = rate * 60 / tempo
    events = []
    for label, points in lanes.items():
        bend = label == "pitch_bend"
        if not bend and label not in _CONTROLLER_PREFIXES:
            raise ValueError(f"unsupported sfizz MIDI controller {label}")
        # Keep the saved plug-in state until the first message. Collapse tied
        # knots before removing repeats at MIDI wire precision.
        samples = controller_points(points, rate, tempo, pitch_bend=bend, midi=True)
        levels = {frame: round(value * (8192 if bend else 127)) for frame, value in samples}
        previous = None
        for frame, level in levels.items():
            if level == previous:
                continue
            previous = level
            if bend:
                value = min(level + 8192, 16383)
                message = bytes((0xe0, value & 127, value >> 7))
            else:
                message = _CONTROLLER_PREFIXES[label] + bytes((level,))
            events.append((frame, message))
    return sorted(events, key=lambda event: event[0])


def midi_schedule(notes, tempo, rate, block_size, controllers=()):
    """Encode the chronological post-effect MIDI 1 stream as a type-0 SMF.

    Controllers precede notes at the same frame, as in the native VST3 event
    merger. Same-time note-offs precede note-ons; otherwise preserve chronology
    and the caller's tied order. JUCE reorders oppositely typed events at the
    same tick, so put a later note-off in the same frame at a new tick.
    """
    frames_per_beat = rate * 60 / tempo
    # A sentinel sample puts controllers before all notes in their frame.
    events = [(frame, -1, False, message) for frame, message in controllers]
    for pitch, velocity, start, length, release in notes:
        end = start + length
        if (not 0 <= pitch <= 127 or not 1 <= velocity <= 127 or not 0 <= release <= 127
                or not 0 <= start < end or not math.isfinite(end)):
            raise ValueError("invalid sfizz MIDI note")
        start_sample, end_sample = (round(beat * frames_per_beat, 8) for beat in (start, end))
        if int(start_sample) == int(end_sample):
            raise ValueError(f"sfizz MIDI note {pitch} has no duration at {rate} Hz")
        # A fractional attack belongs to the first sample at or after it.
        # Keep an accepted boundary-crossing gate at least one sample long.
        start_frame = math.ceil(start_sample)
        end_frame = max(start_frame + 1, math.ceil(end_sample))
        events.extend(((start_frame, start_sample, True, bytes((0x90, pitch, velocity))),
                       (end_frame, end_sample, False, bytes((0x80, pitch, release)))))
    events.sort(key=lambda event: event[:3])
    active = set()
    per_block = Counter()
    # 30,000 ticks/quarter at 30,000 us/quarter yields one tick per us.
    # Choose ticks inside the frame so roundoff in JUCE's seconds->frame cast
    # cannot place a boundary tick one frame early.
    track = bytearray(b"\0\xff\x51\x03" + (30000).to_bytes(3, "big"))
    previous_tick, previous_frame, previous_on = 0, -1, False
    for frame, sample, on, message in events:
        if on:
            pitch = message[1]
            if pitch in active:
                beat = sample / frames_per_beat
                raise ValueError(f"overlapping same-pitch sfizz MIDI note {pitch} at beat {beat:g}")
            active.add(pitch)
        elif sample >= 0:
            active.remove(message[1])
        elif frame % block_size:
            raise ValueError("sfizz MIDI controller is not aligned to its host block")
        if frame >= 1 << 31:
            raise ValueError("sfizz MIDI exceeds the host's sample-position range")
        block = frame // block_size
        per_block[block] += 1
        # In all-events mode JUCE also counts the two SMF meta events.
        if per_block[block] > (2046 if controllers else 2048):
            raise ValueError("sfizz MIDI exceeds JUCE's 2048 events per block")
        if frame != previous_frame:
            tick = frame * 1_000_000 // rate + 1
        else:
            tick = previous_tick + int(previous_on and not on)
        tick_frame, fraction = divmod(tick * rate, 1_000_000)
        if tick_frame != frame or not fraction:
            raise ValueError("too many ordered sfizz MIDI events at the same sample")
        track.extend(_vlq(tick - previous_tick))
        track.extend(message)
        previous_tick, previous_frame, previous_on = tick, frame, on
    track.extend(b"\0\xff\x2f\0")
    return struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, 30000, b"MTrk", len(track)) + track


def make_instrument(engine, name, patch, root, notes, tempo, rate, block_size, sfizz_plugin=None, *, controllers=()):
    """Load the relocated component and fully ordered MIDI into a stereo host node."""
    if sfizz_plugin is None:
        raise ValueError(f"sfizz VST3 {RELEASE} requires --sfizz-plugin or the sfizz_plugin render argument")
    plugin = Path(sfizz_plugin).resolve()
    if not plugin.is_dir() or plugin.suffix.lower() != ".vst3":
        raise ValueError(f"expected the sfizz {RELEASE} .vst3 bundle: {plugin}")
    info = plugin / "Contents/Info.plist"
    if info.is_file():
        version = plistlib.loads(info.read_bytes()).get("CFBundleVersion")
        if version != RELEASE:
            raise ValueError(f"expected sfizz {RELEASE}, found bundle version {version!r}")
    component = project_component(patch, root)
    schedule = midi_schedule(notes, tempo, rate, block_size, controllers)
    processor = engine.make_plugin_processor(name, str(plugin))
    if (processor.get_num_input_channels(), processor.get_num_output_channels()) != (0, 2):
        raise ValueError("sfizz requires a zero-input, stereo VST3 instrument")
    with tempfile.TemporaryDirectory(prefix="a2dd-sfizz-") as temp:
        preset = Path(temp) / "patch.vstpreset"
        preset.write_bytes(vst3_preset(component))
        if not processor.load_vst3_preset(str(preset)):
            raise RuntimeError("DawDreamer could not restore the sfizz VST3 component")
        sequence = Path(temp) / "notes.mid"
        sequence.write_bytes(schedule)
        if not processor.load_midi(str(sequence), beats=False, clear_previous=True, all_events=bool(controllers)):
            raise RuntimeError("DawDreamer could not load the ordered sfizz MIDI schedule")
    event_count = 2 * len(notes) + (len(controllers) + 2 if controllers else 0)
    if processor.n_midi_events != event_count:
        raise ValueError("DawDreamer changed the number of sfizz MIDI events")
    return processor


def render_performance(daw, name, patch, root, notes, tempo, rate, seconds, sfizz_plugin):
    """Render sfizz independently of the mix graph's DSP block size."""
    import numpy as np

    controllers = controller_events(patch.get("midi_controllers", {}), tempo, rate)
    # Keep the 512-frame Live render geometry for sampled attacks. JUCE
    # delivers VST3 controller changes at block starts, so controller-bearing
    # tracks still need blocks aligned to their event grid.
    block = controller_block(math.gcd(*(frame for frame, _ in controllers))) if controllers else 512
    engine = daw.RenderEngine(rate, block)
    engine.set_bpm(tempo)
    processor = make_instrument(engine, name, patch, root, notes, tempo, rate, block, sfizz_plugin,
                                controllers=controllers)
    frames = max(1, math.ceil(seconds * rate))
    if not engine.load_graph([(processor, [])]) or not engine.render((frames + 1) / rate):
        raise RuntimeError("isolated sfizz render failed")
    audio = engine.get_audio()[:, :frames]
    if audio.shape != (2, frames) or not np.isfinite(audio).all():
        raise ValueError("invalid isolated sfizz audio")
    return np.ascontiguousarray(audio, dtype=np.float32)
