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

    def test_cli_layered_simpler(self):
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
            self.assertEqual(len(pad.findall(".//OriginalSimpler")), 1)
        soft, hard = a.findall(".//OriginalSimpler/Player/MultiSampleMap/SampleParts/MultiSamplePart")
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
        # A saved Set wraps the same sample map in a fully populated Simpler.
        device = read(FIXTURES / "devices/Simpler.als").find(".//OriginalSimpler")
        player = device.find("Player")
        set_value(player, "Snap", value(rack, ".//OriginalSimpler/Player/Snap"))
        player.remove(player.find("MultiSampleMap"))
        player.append(blend)
        self.assertTrue(simpler(device, self.sfz)["sample_layers"][0]["controls"]["layerPower"])
        player.remove(blend)
        player.append(cycle)
        first, second = simpler(device, self.sfz)["sample_layers"]
        notes = [(60, v, i, .1) for i, v in enumerate([90, 10, 90, 90])]
        self.assertEqual(layer_notes(first, notes), [notes[0], notes[3]])
        self.assertEqual(layer_notes(second, notes), [notes[2]])

    def test_rejects_unrepresentable_maps_before_writing(self):
        for opcode in ("seq_length=2", "trigger=release", "off_by=2", "lorand=0.1",
                       "loop_mode=loop_continuous", "lovel=90 hivel=40"):
            self.sfz.write_text(f"<region> key=38 sample=../Hard.wav {opcode}")
            with self.subTest(opcode=opcode), self.assertRaises(ValueError):
                write_drum_rack(self.sfz, self.rack, asset_root=self.root)
            self.assertFalse(self.rack.exists())
