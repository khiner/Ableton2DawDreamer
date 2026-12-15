from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import soundfile as sf

from ableton2dawdreamer.cli import main
from ableton2dawdreamer.drum_rack import write_drum_rack
from ableton2dawdreamer.instruments import simpler
from ableton2dawdreamer.live_xml import value
from ableton2dawdreamer.runtime.instruments import layer_notes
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

    def test_articulations_require_opt_in(self):
        self.sfz.write_text("""<group> key=49 sample=../Hard.wav
            <region> hipolyaft=0 off_by=7
            <region> trigger=release_key
            <region> lopolyaft=1 group=7""")
        with self.assertRaisesRegex(ValueError, "--skip-articulations"):
            write_drum_rack(self.sfz, self.rack, asset_root=self.root)
        messages = StringIO()
        with redirect_stderr(messages):
            main(["drum-rack", str(self.sfz), str(self.rack), "--asset-root", str(self.root),
                  "--skip-articulations"])
        self.assertIn("skipped 2", messages.getvalue())
        self.assertEqual(len(read(self.rack).findall(".//MultiSamplePart")), 1)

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

    def test_rejects_unrepresentable_maps_before_writing(self):
        for opcode in ("seq_length=2", "trigger=release", "off_by=2", "lorand=0.1",
                       "loop_mode=loop_continuous", "lovel=90 hivel=40", "locc4=20 hicc4=10",
                       "locc11=55", "tune=$UNDEFINED", "trigger=legato"):
            self.sfz.write_text(f"<region> key=38 sample=../Hard.wav {opcode}")
            with self.subTest(opcode=opcode), self.assertRaises(ValueError):
                write_drum_rack(self.sfz, self.rack, asset_root=self.root)
            self.assertFalse(self.rack.exists())
