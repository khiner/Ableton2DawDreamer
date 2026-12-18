from pathlib import Path
from struct import pack, pack_into
import tempfile
import unittest

import soundfile as sf

from ableton2dawdreamer.cli import main
from ableton2dawdreamer.drum_rack import write_drum_rack
from ableton2dawdreamer.instruments import simpler
from ableton2dawdreamer.live_xml import value
from ableton2dawdreamer.midi_devices import parse_midi
from ableton2dawdreamer.runtime.instruments import layer_notes
from ableton2dawdreamer.runtime.midi import apply_midi
from ableton2dawdreamer.runtime.sampler import render as render_sampler
from tests.live_set_xml import FIXTURES, read, set_value


class DrumRackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sfz = self.root / "maps/Kit.sfz"
        self.sfz.parent.mkdir()
        self.rack = self.root / "Kit.adg"
        for name in ("Soft hit", "Hard"):
            sf.write(self.root / f"{name}.wav", [0.1] * 1200, 48000)

    def test_cli_sampler_and_simpler(self):
        self.sfz.write_text('<control> default_path=../ label_key36=Kick & Sub\n'
                            '<global> loop_mode=one_shot group=85 off_by=85 amp_veltrack=0\n'
                            '<master> key=C2\n#include "hits.sfz"\n')
        (self.sfz.parent / "hits.sfz").write_text(
            '<group> sample=Soft hit.wav\n<region> hivel=63\n'
            '<region> lovel=64 sample=Hard.wav volume=-6\n'
            '<group> key=Db2\n<region> sample=Hard.wav offset=10 end=999 transpose=2 tune=25\n')
        main(["drum-rack", str(self.sfz), str(self.rack), "--asset-root", str(self.root)])
        a, b = read(self.rack).findall("./GroupDevicePreset/BranchPresets/DrumBranchPreset")
        self.assertEqual(value(a, "Name"), "Kick & Sub")
        self.assertEqual([value(p, "ZoneSettings/ReceivingNote") for p in (a, b)], ["92", "91"])
        for pad in (a, b):
            self.assertEqual(value(pad, "ZoneSettings/ChokeGroup"), "1")
        self.assertEqual(value(a, ".//MultiSampler/Globals/IsSimpler"), "false")
        self.assertEqual(value(b, ".//OriginalSimpler/Globals/IsSimpler"), "true")
        soft, hard = a.findall(".//MultiSampler/Player/MultiSampleMap/SampleParts/MultiSamplePart")
        self.assertEqual(Path(value(soft, "SampleRef/FileRef/Path")), (self.root / "Soft hit.wav").resolve())
        self.assertEqual((value(soft, "VelocityRange/Max"), value(hard, "VelocityRange/Min")), ("63", "64"))
        self.assertAlmostEqual(float(value(hard, "Volume")), 10 ** (-6 / 20))
        zone = b.find(".//MultiSamplePart")
        self.assertEqual([float(value(zone, k)) for k in ("SampleStart", "SampleEnd", "RootKey", "Detune")],
                         [10, 999, 58, 25])
        with self.assertRaises(FileExistsError):
            write_drum_rack(self.sfz, self.rack, asset_root=self.root)

    def test_crossfade_and_cycle(self):
        self.sfz.write_text("""<control> default_path=../
            <group> key=36
            <region> sample=Soft hit.wav xfout_lovel=56 xfout_hivel=80
            <region> sample=Hard.wav xfin_lovel=56 xfin_hivel=80
            <group> key=38 seq_length=2
            <region> sample=Hard.wav seq_position=2 lovel=80
            <region> sample=Soft hit.wav seq_position=1 lovel=80""")
        write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        rack = read(self.rack)
        blend, cycle = rack.findall(".//MultiSampleMap")
        self.assertEqual(value(blend, "LayerCrossfade"), "1")
        self.assertEqual([[int(value(zone, key)) for key in ("Min", "CrossfadeMin", "CrossfadeMax", "Max")]
                          for zone in blend.findall(".//VelocityRange")], [[1, 1, 56, 80], [56, 80, 127, 127]])
        self.assertEqual(value(cycle, "RoundRobin"), "true")
        self.assertEqual([value(p, "Name") for p in cycle.findall(".//MultiSamplePart")], ["Soft hit", "Hard"])
        self.assertTrue(self.layers(blend)[0]["controls"]["layerPower"])
        first, second = self.layers(cycle)
        notes = [(60, v, i, .1) for i, v in enumerate([90, 10, 90, 90])]
        self.assertEqual(layer_notes(first, notes), [notes[0], notes[3]])
        self.assertEqual(layer_notes(second, notes), [notes[2]])

    def layers(self, sample_map):
        # A saved Set wraps the same sample map in a fully populated Simpler.
        device = read(FIXTURES / "devices/Simpler.als").find(".//OriginalSimpler")
        player = device.find("Player")
        set_value(player, "Snap", False)
        player.remove(player.find("MultiSampleMap"))
        player.append(sample_map)
        return simpler(device, self.sfz)["sample_layers"]

    def test_pedal_macros_and_chokes(self):
        self.sfz.write_text("""#define $HAT F#2
            #define $FILE hats.sfz
            <control> default_path=../ set_cc4=64 set_hdcc64=1
            <global> loop_mode=one_shot amp_velcurve_1=.25 amp_velcurve_64=.75
            #include "$FILE"
            <group> key=46 group=2 off_by=1
            <region> sample=Hard.wav locc64=80""")
        (self.sfz.parent / "hats.sfz").write_text("""<group> key=$HAT group=1
            <region> sample=Soft hit.wav hicc4=63
            <region> sample=Hard.wav locc4=64""")
        warnings = write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        self.assertTrue(any("mutual" in w for w in warnings))
        self.assertTrue(any("velocity curves" in w for w in warnings))
        rack = read(self.rack)
        drum = rack.find(".//DrumGroupDevice")
        self.assertEqual([value(drum, f"MacroControls.{i}") for i in (0, 1)], ["64", "127"])
        a, b = rack.findall(".//DrumBranchPreset")
        for pad in (a, b):
            self.assertEqual(value(pad, "ZoneSettings/ChokeGroup"), "1")
        player = a.find(".//MultiSampler/Player")
        self.assertEqual(value(player, "SampleSelector/KeyMidi/NoteOrController"), "0")
        group = b.find(".//InstrumentGroupDevice")
        self.assertEqual(value(group, "MacroControls.0/KeyMidi/NoteOrController"), "1")
        self.assertEqual(value(group, "ChainSelector/KeyMidi/NoteOrController"), "0")
        ranges = player.findall(".//SelectorRange") + b.findall(".//BranchSelectorRange")
        self.assertEqual([(value(z, "Min"), value(z, "Max")) for z in ranges],
                         [("0", "63"), ("64", "127"), ("80", "127")])

    def test_random_and_linked_mics(self):
        pair = "<region> sample=Soft hit.wav hirand=.3\n<region> sample=Hard.wav lorand=.3\n"
        self.sfz.write_text("<control> default_path=../\n<group> key=36\n" + pair +
                            "<group> key=38 output=0\n" + pair + "<group> key=38 output=1\n" + pair)
        warnings = write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        self.assertTrue(any("equal chances" in w for w in warnings))
        single, linked = read(self.rack).findall(".//DrumBranchPreset")
        sample_map = single.find(".//MultiSampleMap")
        self.assertEqual(value(sample_map, "RoundRobinMode"), "3")
        notes = [(60, 95, i, .1) for i in range(30)]
        selections = [layer_notes(layer, notes) for layer in self.layers(sample_map)]
        self.assertTrue(all(selections))
        self.assertCountEqual(sum(selections, []), notes)
        self.assertEqual(len(linked.findall(".//MidiRandom")), 1)
        self.assertEqual(value(linked, ".//MidiRandom/Choices"), "2")
        mics = linked.findall(".//MultiSampler")
        self.assertEqual(len(mics), 2)
        for mic in mics:
            self.assertEqual(value(mic, "Globals/RetriggerMode"), "false")
            self.assertEqual([(value(p, "RootKey"), value(p, "KeyRange/Min"), value(p, "KeyRange/Max"))
                              for p in mic.findall(".//MultiSamplePart")], [("61",)*3, ("62",)*3])

    def test_key_release_preserves_the_attack_and_fires_once_at_key_up(self):
        self.sfz.write_text('''<group> key=38 sample=../Hard.wav
            <region> loop_mode=loop_sustain loop_start=10 loop_end=999
            <region> trigger=release_key sample=../Soft hit.wav lovel=80
            <region> trigger=release_key sample=../Hard.wav output=1 lovel=80''')
        write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        attack, release = read(self.rack).findall(
            "GroupDevicePreset/BranchPresets/DrumBranchPreset/DevicePresets/"
            "GroupDevicePreset/BranchPresets/InstrumentBranchPreset")
        self.assertEqual(value(attack, "Name"), "Attack")
        self.assertIsNone(attack.find(".//MidiNoteLength"))
        self.assertEqual(value(attack, ".//ReleaseLoop/Mode"), "0")
        self.assertEqual(value(release, "Name"), "Key Release")
        devices = release.find("DevicePresets")
        length, samples = devices
        midi = parse_midi(length.find("Device/MidiNoteLength"), 120)
        self.assertTrue(midi["note_off"])
        notes = [(60, 100, 0., 2., 15), (60, 90, 3., .5, 20)]
        self.assertEqual(apply_midi(notes, [midi], 120, include_release_velocity=True),
                         [(60, 100, 2., .02, 64), (60, 90, 3.5, .02, 64)])
        self.assertCountEqual([value(p, "Name") for p in samples.findall(".//MultiSamplePart")],
                              ["Soft hit", "Hard"])
        self.assertEqual([value(p, "LoopMode") for p in samples.findall(".//Envelope")], ["4", "4"])
        self.assertEqual([value(p, "Min") for p in samples.findall(".//MultiSamplePart/VelocityRange")],
                         ["80", "80"])

    def test_rejects_unsupported_articulations_without_writing(self):
        for opcode, error in (("trigger=release", "pedal-deferred trigger=release"),
                              ("lopolyaft=1", "polyphonic aftertouch"),
                              ("hipolyaft=0", "polyphonic aftertouch")):
            self.sfz.write_text(f"<group> key=49 sample=../Hard.wav\n<region>\n<region> {opcode}\n")
            with self.subTest(opcode=opcode):
                with self.assertRaisesRegex(ValueError, error):
                    write_drum_rack(self.sfz, self.rack, asset_root=self.root)
                self.assertFalse(self.rack.exists())

    def test_last_note_keyswitches_become_articulation_chains(self):
        self.sfz.write_text('''<global> sw_lokey=48 sw_hikey=49 sw_default=49 key=38
            <region> sample=../Soft hit.wav sw_last=C3 sw_label=Soft
            <region> sample=../Hard.wav sw_last=49 sw_label=Hard''')
        warnings = write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        root = read(self.rack)
        self.assertEqual(value(root, ".//DrumGroupDevice/MacroDisplayNames.0"), "Articulation")
        self.assertEqual(value(root, ".//DrumGroupDevice/MacroControls.0"), "64")
        inst = root.find(".//InstrumentGroupDevice")
        for control in ("MacroControls.0", "ChainSelector"):
            self.assertEqual(value(inst, f"{control}/KeyMidi/NoteOrController"), "0")
            self.assertEqual(value(inst, control), "64")
        soft, hard = root.findall(".//InstrumentBranchPreset")
        for chain, name, low, high in ((soft, "Soft", "0", "63"), (hard, "Hard", "64", "127")):
            self.assertEqual(value(chain, "Name"), name)
            self.assertEqual(value(chain, "BranchSelectorRange/Min"), low)
            self.assertEqual(value(chain, "BranchSelectorRange/Max"), high)
            self.assertIsNotNone(chain.find(".//MultiSamplePart"))
        self.assertIn("use the Articulation rack macro instead of SFZ keyswitch notes", warnings)

    def test_sparse_sequences_preserve_silent_steps_and_overlapping_layers(self):
        self.sfz.write_text('''<global> key=38 ampeg_dynamic=1 seq_length=2
            <region> sample=../Soft hit.wav xfin_lovel=1 xfin_hivel=64 seq_position=1
            <region> sample=../Hard.wav xfout_lovel=64 xfout_hivel=127 seq_position=1''')
        write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        root = read(self.rack)
        midi = parse_midi(root.find(".//MidiRandom"), 120)
        notes = apply_midi([(60, 64, i, .25) for i in range(4)], [midi], 120)
        self.assertEqual([n[0] for n in notes], [60, 61, 60, 61])
        parts = root.findall(".//MultiSamplePart")
        self.assertEqual(len(parts), 2)
        for part in parts:
            self.assertEqual([value(part, key) for key in ("KeyRange/Min", "KeyRange/Max", "RootKey")],
                             ["60", "60", "60"])
        self.assertEqual(value(root, ".//MultiSampleMap/RoundRobin"), "false")

    def test_parallel_cycles_on_one_output(self):
        self.sfz.write_text("<control> default_path=../\n<global> key=36 loop_mode=one_shot\n" +
                            "".join(f"<region> sample={mic}.wav lovel={lo} hivel={hi} "
                                    f"seq_length={count} seq_position={i} region_label={mic}-{i}\n"
                                    for mic in ("Soft hit", "Hard")
                                    for lo, hi, count in ((1, 90, 2), (91, 127, 3))
                                    for i in range(1, count + 1)))
        write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        samples = read(self.rack).findall(".//MultiSampleMap")
        self.assertEqual(len(samples), 2)
        notes = [(60, v, i, .1) for i, v in enumerate([90, 91, 91, 90, 91, 91])]
        for sample_map in samples:
            hits = [layer_notes(layer, notes) for layer in self.layers(sample_map)]
            self.assertEqual(hits, [[notes[0]], [notes[3]], [notes[1], notes[5]], [notes[2]], [notes[4]]])

    def test_keeps_a_round_robin_together_with_different_velocity_curves(self):
        self.sfz.write_text('''<global> key=38 seq_length=2
            <region> sample=../Soft hit.wav amp_velcurve_90=1
            <region> sample=../Hard.wav seq_position=2 amp_velcurve_90=.5''')
        write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        sample_map, = read(self.rack).findall(".//MultiSampleMap")
        self.assertEqual(value(sample_map, "RoundRobin"), "true")
        self.assertEqual([value(p, "Name") for p in sample_map.findall(".//MultiSamplePart")],
                         ["Soft hit", "Hard"])

    def test_selects_initial_cc_regions_and_preserves_silent_chokes(self):
        self.sfz.write_text('''<control> set_cc21=64
            <curve> curve_index=7 v000=0 v127=1
            <region> key=42 sample=../Soft hit.wav hicc21=64
            <region> key=42 sample=../Hard.wav locc21=65
            <region> key=42 sample=../Hard.wav seq_position=2
            <region> key=42 sample=*silence group=3 off_by=1
            <region> key=42 sample=*silence group=3 off_by=2
            <region> key=46 sample=../Hard.wav group=1
            <region> key=47 sample=../Hard.wav group=2
            <region> key=48 sample=../Hard.wav off_by=99''')
        warnings = write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        closed, open_a, open_b, other = read(self.rack).findall(".//DrumBranchPreset")
        self.assertEqual([value(p, "ZoneSettings/ChokeGroup") for p in (closed, open_a, open_b, other)],
                         ["1", "1", "1", "0"])
        self.assertEqual([value(p, "Name") for p in closed.findall(".//MultiSamplePart")], ["Soft hit"])
        self.assertIn("fixed CC21 region selection at its initial value", warnings)
        self.assertIn("omitted SFZ controller curves", warnings)
        self.assertIn("ignored choke targets with no playable regions", warnings)

    def test_preserves_sfizz_volume_above_24_db(self):
        self.sfz.write_text('''<control> set_cc7=127
            <global> sample=../Hard.wav global_volume=-2
            <master> master_volume=3
            <group> group_volume=4 amplitude=50
            <region> key=36 volume=37.016355
            <region> key=38 volume=23 volume_oncc7=14.016355''')
        write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        parts = read(self.rack).findall(".//MultiSamplePart")
        self.assertEqual(len(parts), 2)
        for part in parts:
            self.assertAlmostEqual(float(value(part, "Volume")), .5 * 10 ** (42.016355 / 20))

    def test_preserves_valid_envelope_times_up_to_the_live_limit(self):
        self.sfz.write_text('<control> hint_ram_based=1\n'
                            '<region> key=36 sample=../Hard.wav ampeg_release=100\n'
                            '<region> key=38 sample=../Hard.wav ampeg_release=.25\n')
        warnings = write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        envelopes = read(self.rack).findall(".//OriginalSimpler/VolumeAndPan/Envelope")
        self.assertEqual([float(value(e, "ReleaseTime")) for e in envelopes], [60000, 250])
        self.assertIn("limited release to Live's 60-second envelope maximum", warnings)

    def test_loop_points_and_note_off_behavior(self):
        wav = self.root / "Hard.wav"
        sf.write(wav, [0.] * 480 + [.4] * 960 + [0.] * 3360, 48000)
        audio = bytearray(wav.read_bytes())
        metadata = pack("<15I", 0, 0, 0, 60, 0, 0, 0, 1, 0, 0, 0, 480, 1439, 0, 0)
        audio += pack("<4sI", b"smpl", len(metadata)) + metadata
        pack_into("<I", audio, 4, len(audio) - 8)
        wav.write_bytes(audio)
        self.sfz.write_text('''<global> sample=../Hard.wav ampeg_release=.2 amp_veltrack=0
            <region> key=36 loop_mode=loop_continuous
            <region> key=38 loop_mode=loop_sustain loop_start=600 loop_end=1199''')
        write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        continuous, sustain = read(self.rack).findall(".//MultiSampler")
        for preset, expected in ((continuous, (480, 1439, 3)), (sustain, (600, 1199, 0))):
            with self.subTest(release_mode=expected[-1]):
                sample_map = preset.find("Player/MultiSampleMap")
                part = sample_map.find("SampleParts/MultiSamplePart")
                self.assertEqual(tuple(int(value(part, key)) for key in
                                       ("SustainLoop/Start", "SustainLoop/End", "ReleaseLoop/Mode")), expected)
                # Use a Live-saved device shell, as Live fills defaults when inserting a preset.
                device = read(FIXTURES / "devices/Simpler.als").find(".//OriginalSimpler")
                device.tag = "MultiSampler"
                for key, setting in {"Globals/IsSimpler": False, "Player/Snap": False,
                                     "VolumeAndPan/Volume": 0, "VolumeAndPan/VolumeVelScale": 0,
                                     "Pitch/Envelope/IsOn": False}.items():
                    set_value(device, key, setting)
                envelope = preset.find("VolumeAndPan/Envelope")
                for key in ("LoopMode", "AttackTime", "DecayTime", "SustainLevel", "ReleaseTime"):
                    set_value(device, f"VolumeAndPan/Envelope/{key}", value(envelope, key))
                player = device.find("Player")
                player.remove(player.find("MultiSampleMap"))
                player.append(sample_map)
                patch = simpler(device, self.sfz)
                pcm = render_sampler(patch, self.root, [(60, 100, 0, .3, 64)], 1, 48000, .5)[0]
                self.assertGreater(abs(pcm[12000:13920]).max(), .1)
                if expected[-1] == 3:
                    self.assertGreater(abs(pcm[18240:19200]).max(), .005)
                else:
                    self.assertLess(abs(pcm[18240:19200]).max(), 1e-7)

    def test_fixes_cc_crossfade_at_its_initial_value(self):
        self.sfz.write_text('''<control> set_cc1=32
            <region> key=38 sample=../Hard.wav xfin_locc1=0 xfin_hicc1=64''')
        warnings = write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        self.assertAlmostEqual(float(value(read(self.rack), ".//MultiSamplePart/Volume")), .5 ** .5)
        self.assertIn("fixed CC1 crossfade at its initial value", warnings)

    def test_rejects_unrepresentable_maps_before_writing(self):
        for opcode in ("seq_length=1 seq_position=2", "trigger=release", "off_by=-2", "lorand=0.1",
                       "loop_mode=loop_continuous loop_start=100 loop_end=40", "lovel=90 hivel=40", "locc4=20 hicc4=10",
                       "ampeg_release=-1", "ampeg_release=nan", "ampeg_release=inf",
                       "volume=nan", "volume=inf", "volume=7000", "tune=$UNDEFINED", "trigger=legato"):
            self.sfz.write_text(f"<region> key=38 sample=../Hard.wav {opcode}")
            with self.subTest(opcode=opcode), self.assertRaises(ValueError):
                write_drum_rack(self.sfz, self.rack, asset_root=self.root)
            self.assertFalse(self.rack.exists())
