"""Compare predicted MIDI to Live post-effect recordings."""
from collections import Counter, defaultdict
import gzip
import xml.etree.ElementTree as ET

from ableton2dawdreamer.live_xml import ArrangementClip
from ableton2dawdreamer.convert import clip_notes
from ableton2dawdreamer.live_xml import fixed_tempo, value
from ableton2dawdreamer.midi_devices import parse_midi
from ableton2dawdreamer.runtime.midi import UnboundedNoteEcho, apply_midi

CLIPS = "DeviceChain/MainSequencer/ClipTimeable/ArrangerAutomation/Events/MidiClip"


def tracks(path):
    with gzip.open(path) as source:
        root = ET.parse(source)
    return fixed_tempo(root.find(".//MainTrack")), root.findall(".//Tracks/MidiTrack")


def recording_pairs(channels):
    by_name = {value(track, "Name/EffectiveName"): track for track in channels}
    return ((name, track, by_name["Record " + name])
            for name, track in by_name.items() if not name.startswith("Record "))


def events(track, *, include_scale=False):
    notes = (note for clip in track.findall(CLIPS) for note in clip_notes(ArrangementClip(clip), include_scale=include_scale))
    return sorted(notes, key=lambda note: note[2])


def recorded_events(track, *, release=False, order_by_id=False):
    notes = []
    for clip in track.findall(CLIPS):
        offset = (float(value(clip, "CurrentStart")) - float(value(clip, "Loop/LoopStart"))
                  - float(value(clip, "Loop/StartRelative")))
        for key in clip.findall("Notes/KeyTracks/KeyTrack"):
            pitch = int(value(key, "MidiKey"))
            for note in key.findall("Notes/MidiNoteEvent"):
                onset = offset + float(note.get("Time"))
                event = (pitch, float(note.get("Velocity")), onset, float(note.get("Duration")))
                if release:
                    event += (float(note.get("OffVelocity", 64)),)
                order = (onset, int(note.get("NoteId")), event) if order_by_id else (onset,)
                notes.append((order, event))
    return [event for _, event in sorted(notes, key=lambda entry: entry[0])]


def predicted(track, tempo, *, release=False, end_beat=None, global_groove=0):
    chain = track.findall("DeviceChain/DeviceChain/Devices/*")
    devices = [d for node in chain if (d := parse_midi(node, tempo, global_groove=global_groove)) is not None]
    include_scale = any(d.get("enabled") and d.get("use_current_scale") for d in devices)
    notes = events(track, include_scale=include_scale)
    options = dict(quantize_velocity=False, include_release_velocity=release, end_beat=end_beat)
    try:
        return apply_midi(notes, devices, tempo, **options)
    except UnboundedNoteEcho:
        if end_beat is None:
            raise
        return apply_midi(notes, devices, tempo, echo_end_beat=end_beat, **options)


def midi(path, *, release=False, cases=None, velocity_tolerance=0.00002):
    tempo, channels = tracks(path)
    with gzip.open(path) as source:
        main = ET.parse(source).find(".//MainTrack")
    global_groove = float(value(main, "DeviceChain/Mixer/GlobalGrooveAmount", "0"))
    report = {}
    for name, source, recorder in recording_pairs(channels):
        if cases is not None and name not in cases:
            continue
        end_beat = max((float(value(clip, "CurrentEnd")) for clip in recorder.findall(CLIPS)), default=None)
        expected = predicted(source, tempo, release=release, end_beat=end_beat, global_groove=global_groove)
        actual = recorded_events(recorder, release=release)
        groups = defaultdict(lambda: [[], []])
        for side, notes in enumerate((expected, actual)):
            for note in notes:
                groups[note[0]][side].append(note)
        delta = []
        differences = []
        missing = extra = 0
        for pitch, (left, right) in groups.items():
            missing += max(0, len(left) - len(right))
            extra += max(0, len(right) - len(left))
            for expected_note, actual_note in zip(left, right):
                _, v, t, d, *off = expected_note
                _, av, at, ad, *actual_off = actual_note
                errors = (abs(v-av), abs(at-t), abs((at+ad)-(t+d)),
                          abs(off[0] - actual_off[0]) if release else 0)
                delta.append(errors)
                if max(errors[0], errors[3]) > velocity_tolerance or max(errors[1:3]) > 1/960:
                    differences.append(dict(expected=expected_note, recorded=actual_note))
            for n in left[len(right):]:
                differences.append(dict(expected=n, recorded=None))
            for n in right[len(left):]:
                differences.append(dict(expected=None, recorded=n))
        report[name] = dict(passed=bool(expected) and not differences, differences=differences, expected=len(expected), recorded=len(actual), missing=missing, extra=extra,
                            max_velocity_error=max((x[0] for x in delta), default=None),
                            max_onset_beats=max((x[1] for x in delta), default=None),
                            max_release_beats=max((x[2] for x in delta), default=None))
    return report


def seeded(path):
    """Compare stochastic support and frequencies without requiring Live's random stream."""
    tempo, channels = tracks(path)
    by_name = {value(track, "Name/EffectiveName"): track for track in channels}
    report = {}
    for name in ("Seeded velocity", "Seeded pitch", "Seeded chord"):
        source = by_name[name]
        inputs = events(source)
        expected = predicted(source, tempo)
        actual = recorded_events(by_name["Record " + name])
        count = len(inputs)
        input_times = {round(note[2] * 16) for note in inputs}
        time_error = max(
            (abs(note[2] - round(note[2] * 16) / 16) for note in actual), default=0)
        slots = [(note[0], round(note[2] * 16)) for note in actual]
        on_grid = all(tick in input_times for _, tick in slots)
        unique = len(set(slots)) == len(slots)
        gate_error = max((abs(note[3] - 1 / 32) for note in actual), default=0)
        if name == "Seeded velocity":
            mean = lambda notes: sum(note[1] for note in notes) / len(notes)
            measured = [note[1] for note in actual]
            expected_mean = mean(expected)
            measured_mean = mean(actual) if actual else None
            passed = len(actual) == count and all(
                67 <= velocity <= 109 for velocity in measured)
            passed = passed and abs(expected_mean - measured_mean) <= 3
            result = dict(expected_mean=expected_mean, recorded_mean=measured_mean,
                          minimum=min(measured, default=None), maximum=max(measured, default=None))
        else:
            left = Counter(note[0] for note in expected)
            right = Counter(note[0] for note in actual)
            passed = left.keys() == right.keys() and all(
                abs(right[pitch] - left[pitch]) / count <= 0.10 for pitch in left)
            if name == "Seeded pitch":
                passed = passed and len(actual) == count
            else:
                passed = passed and right[60] == count
            result = dict(expected_counts=dict(left), recorded_counts=dict(right))
        report[name] = dict(result, passed=(passed and on_grid and unique
                                           and max(time_error, gate_error) <= 1 / 960),
                            expected=len(expected), recorded=len(actual), max_onset_beats=time_error,
                            max_gate_error_beats=gate_error)
    return report
