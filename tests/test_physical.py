"""Portable Collision and Corpus patches and Live 12.4.17 reference measurements."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.physical import corpus, collision
from ableton2dawdreamer.runtime.midi_sidechain import tuning
from ableton2dawdreamer.runtime.physical import strike_notes
from ableton2dawdreamer.runtime.render import render
from tests import FIXTURES
from tests.live_set_xml import envelope, read, saved_device
from tests.test_device_routing import audio_track, moved_project
from tests.test_mix_stems import strip
from tests.test_render import render_cli


BODY = dict(Transpose=0, FineTranspose=0, Decay=.5, DecayOnNoteOff=0, Radius=.5, TubeOpening=1,
            Ratio=0, AmpFreq=0, Inharmonics=0, Bleed=0, ListeningXL=.32, ListeningXR=.66)
LFO = dict(OnOff=False, Type=0, Sync=0, Rate=.5, SyncRate=4, Amount=.5)


def insert(**settings):
    controls = dict(BODY, On=True, ResonanceType=0, ResonatorQuality=3, Frequency=.5,
                    FreqDamping=0, Detune=0, ExcitationX=.63, LfoStereoMode=0, LfoSpin=0,
                    LfoPhase=180, LfoOffset=0, FilterOn=False, FilterMidFreq=1000, FilterBandWidth=2,
                    Drive=.5, StereoWidth=1, DryWet=1, MidiPitch=False, MidiGate=False, MidiMode=0,
                    PitchBendRange=2, **{"Lfo"+k: v for k, v in LFO.items()})
    return saved_device("Corpus", controls | settings, manual=True)


def synth(**settings):
    controls = dict(On=True, Volume=.5, Polyphony=2, ResonatorOrder=0, Retrigger=True, PitchBendRange=2)
    for source, slots in (("PitchBend", 1), ("ModWheel", 2), ("ChannelPressure", 2)):
        for i in range(1, slots+1):
            for name in ("Target", "Amount"):
                controls[f"{source}Target{i}/{name}"] = 0
    for name, fields in (("Mallet", dict(OnOff=True, Volume=.5, Stiffness=.5, NoiseAmount=0, NoiseColor=.5)),
                         ("Noise", dict(OnOff=False, Volume=.5, Freq=.65, Q=0, Attack=.1, Decay=.2,
                                        Sustain=.5, Release=.25, FilterType=0, EnvToFreq=0))):
        controls.update({name+"/"+key: v for key, v in fields.items()})
        for field in (("Volume", "Stiffness", "NoiseAmount") if name == "Mallet" else ("Volume", "Freq")):
            for prefix in ("Vel", "Key"):
                controls[f"{name}/{prefix}To{field}"] = 0
    for i in (1, 2):
        resonator = dict(BODY, Type=0, Quality=3, HitX=.63, Damp=0, OnOff=i == 1, KeyToTranspose=1,
                         StartTranspose=0, StartTime=.5, RandomToHitX=0, Pan=0, Volume=.5)
        for prefix, fields in (("Key", "Decay Damp Radius Pan"),
                               ("Vel", "StartTranspose Decay Damp Radius Inharmonics TubeOpening")):
            resonator.update({prefix+"To"+key: 0 for key in fields.split()})
        osc = dict(LFO, Retrigger=True, Phase=0, KeyToRate=0, VelToAmount=0)
        for j in (1, 2):
            osc[f"Target{j}/Target"] = 0
            osc[f"Target{j}/Amount"] = 0
        controls.update({f"Lfo{i}/{key}": v for key, v in osc.items()})
        controls.update({f"Resonator{i}/{key}": v for key, v in resonator.items()})
    return saved_device("Collision", controls | settings, manual=True)


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "mix.wav"

    def mix(self, rate, *tracks):
        song = dict(tempo=120, end=4, main=strip("Main"), returns=[], tracks=tracks)
        render(song, self.path, rate, tail=0)
        return sf.read(self.path)[0]

    def impulse_response(self, rate, effect, *sources, source_rate=None):
        source_rate = source_rate or rate
        impulse = np.zeros(2*source_rate)
        impulse[source_rate//10] = .125
        track = audio_track(self.folder, "Input", source_rate, impulse)
        track["effects"].append(effect)
        return self.mix(rate, track, *sources)[:, 0]

    def test_corpus_linked_peak_and_latency(self):
        membrane = corpus(insert(ResonanceType=3, Frequency=28/126, Detune=1, Decay=71/126,
                                 FreqDamping=62/126, AmpFreq=-46/126, Inharmonics=.125,
                                 Ratio=1, ExcitationX=1, ListeningXL=80/126, ListeningXR=94/126,
                                 Drive=1, Bleed=1), 120)
        for rate in (44100, 48000):
            x = np.zeros((rate, 2))
            x[6000] = [.63, -.23]
            track = audio_track(self.folder, "Input", rate, x)
            track["effects"].append(membrane)
            y = self.mix(rate, track)
            self.assertEqual(np.argmax(abs(y[:, 0])), 6000)
            np.testing.assert_allclose(y[6000], [1, -.412688], atol=.02)

    def test_nested_instrument_and_midi_keyed_insert(self):
        tree = read(FIXTURES / "devices/Nested Racks.als")
        track = tree.find(".//MidiTrack")
        instrument = synth(Polyphony=0, **{"Resonator1/Quality": 0, "Resonator2/Quality": 0,
                                         "Resonator2/OnOff": True, "Resonator2/Type": 5})
        effect = insert(MidiPitch=True, MidiGate=True, DecayOnNoteOff=.5, DryWet=.4, ResonatorQuality=0,
                        **{"SideChain/RoutedInput/Routable/Target": "MidiIn/Track.500/PostFxOut"})
        group = tree.find(".//InstrumentGroupDevice")
        group.find("Branches")[:] = [group.find("Branches/InstrumentBranch")]
        group.find(".//MidiToAudioDeviceChain/Devices")[:] = [instrument, effect]
        envelope(track, effect, "DryWet", 991221, "FloatEvent", [(0, .4), (2, .7)])
        project, song = moved_project(self.folder, tree)
        chain = song["tracks"][0]["instrument"]["chains"][0]
        self.assertEqual(chain["effects"][0]["midi_source"]["track"], "MidiTrack500")
        self.assertEqual(chain["instrument"]["kind"], "collision")
        for rate in (44100, 48000):
            render_cli(project, self.path, rate, "--tail", ".5", cwd=self.folder)
            audio, sr = sf.read(self.path)
            self.assertEqual(sr, rate)
            self.assertTrue(np.isfinite(audio).all())
            self.assertGreater(abs(audio).max(), .001)

    def test_gate_priority_and_release(self):
        notes = [(48, 100, 0, 1), (65, 100, .25, .5)]
        for mode, middle in ((0, 5), (1, -12)):
            fx = corpus(insert(MidiMode=mode, MidiPitch=True, **{
                "SideChain/RoutedInput/Routable/Target": "MidiIn/Track.5/PreFxOut"}), 120)
            lanes = tuning("corpus", fx["midi_source"], notes, [], 48000, 120)
            np.testing.assert_equal(lanes[:, [0, 6000, 18000, 24000]],
                                    [[-12, middle, -12, -12], [1, 1, 1, 0]])
            chord = [(key, 100, 0, 1) for key in (48, 65)]
            for order in (chord, chord[::-1]):
                lanes = tuning("corpus", fx["midi_source"], order, [], 48000, 120)
                np.testing.assert_equal(lanes[:, -2:], [[middle, middle], [1, 0]])
        with self.assertRaisesRegex(ValueError, "ResonanceType"):
            corpus(insert(ResonanceType=7), 120)
        with self.assertRaisesRegex(ValueError, "Quality"):
            collision(synth(**{"Resonator2/Quality": 4}), 120)

    def test_live_strike_clock(self):
        def starts(device, notes, rate):
            strikes = strike_notes(notes, rate, 120, device)
            return np.array([note[2]*rate/2 for note in strikes])

        # Electric's hammer keeps ticking through short rests and volume ramps.
        piano = dict(kind="electric", controls=dict(transpose=0, forkReleaseTime=0))
        notes = [(72, 120, .25, .5), (72, 120, 1.25, .4), (67, 108, 8.69, .6), (59, 110, 15.25, 1.25)]
        moving = dict(piano, automation={"volume": [[0, .17], [1, .17], [3, .67]]})
        for rate, frames, ramp in ((44100, [5532, 27576, 191632, 336304], 22824),
                                   (48000, [6032, 30032, 208592, 366032], 24848)):
            actual = starts(piano, notes, rate)
            np.testing.assert_allclose(actual[:2], frames[:2], rtol=0, atol=.5)
            np.testing.assert_allclose(actual[2:], frames[2:], rtol=0, atol=16)
            np.testing.assert_array_equal(np.rint(starts(moving, [(60, 90, 1.034, 6)], rate)), [ramp])

        device = collision(synth(), 120)
        # Snapping beat 2.62 to Live's beat grid moves it past the strike tick.
        stepped = dict(device, automation={"level": [[0, .17], [.5, .17], [.5, .67]]})
        for beat, frame in ((2.62 - .01/22050, 57728), (2.62, 57772)):
            np.testing.assert_array_equal(np.rint(starts(stepped, [(60, 90, beat, .68)], 44100)), [frame])

        regular = [(60, 100, i/4, .12) for i in range(6)]
        sparse = [(60+i%4, 100, t, .08) for i, t in enumerate([.25, .76103, 1.01853, 1.13067, 1.50537, 1.65915])]
        short = dict(device, controls=dict(device["controls"], decay1=0, release1=1))
        for rate, steady, gaps in [
            (44100, [16, 5472, 11016, 16516, 22016, 27560], [5488, 16756, 22432, 24896, 33180, 36568]),
            (48000, [16, 5968, 11968, 17968, 23968, 29968], [5984, 18224, 24416, 27152, 36096, 39792]),
        ]:
            np.testing.assert_array_equal(np.rint(starts(device, regular, rate)), steady)
            np.testing.assert_array_equal(np.rint(starts(short, sparse, rate)), gaps)

    def test_live_body_levels_and_tuning(self):
        track = strip("Key")
        # Stereo RMS for one C3 strike through each resonator, in saved model order.
        for rate, levels in ((44100, [-43.13, -43.17, -43, -43.17, -43.76, -43.48, -42.06]),
                             (48000, [-42.4, -42.43, -42.27, -42.43, -43.02, -42.75, -41.34])):
            track.update(notes=[(60, 127, .25, 1.5)], midi=[], instrument=collision(synth(), 120))
            for model, level in enumerate(levels):
                with self.subTest(rate=rate, model=model):
                    track["instrument"]["controls"]["shape1"] = model
                    audio = self.mix(rate, track)
                    if model == 0:
                        start = np.flatnonzero(abs(audio[:, 0]) > 1e-7)[0]
                        self.assertAlmostEqual(start, 5488 if rate == 44100 else 5984, delta=1)
                    hz = np.argmax(abs(np.fft.rfft(audio[:, 0]))) / 2
                    self.assertAlmostEqual(hz, (261.6, 251.25, 241.75)[max(0, model-4)], delta=2)
                    self.assertAlmostEqual(10*np.log10(np.mean(audio**2)), level, delta=2)
            # A soft mallet playing C5 makes leakage of the unfiltered pulse conspicuous.
            track["notes"] = [(84, 100, .25, 1.5)]
            track["instrument"] = collision(synth(**{"Mallet/Stiffness": .35, "Resonator1/Decay": .38}), 120)
            soft = 20*np.log10(self.mix(rate, track).std(axis=0))
            expected = [-67.39, -68.15] if rate == 44100 else [-66.66, -67.43]
            np.testing.assert_allclose(soft, expected, atol=.5)

    def test_live_string_harmonics(self):
        # Compare one upper partial to the fundamental at each quality setting.
        cases = [(3, -8.35), (13, -17.56), (27, -27.7), (27, -3.2)]
        for quality, (harmonic, expected) in enumerate(cases):
            effect = corpus(insert(ResonanceType=2, ResonatorQuality=quality, Frequency=.625,
                                   ExcitationX=0, ListeningXL=0, ListeningXR=.5), 120)
            for rate in (44100, 48000):
                wet = self.impulse_response(rate, effect)
                spectrum = abs(np.fft.rfft(wet, 4*rate))

                def peak(n):
                    index = round(531.88*4*n)
                    return max(spectrum[index-16:index+16])

                self.assertAlmostEqual(20*np.log10(peak(harmonic)/peak(1)), expected, delta=.6)

    def test_live_pipe_opening(self):
        for rate, levels in ((44100, [-56.21, -69.16, -74.16]), (48000, [-59.53, -70.18, -74.16])):
            for opening, level in zip((0, .5, 1), levels):
                effect = corpus(insert(ResonanceType=5, TubeOpening=opening, Decay=.35), 120)
                wet = self.impulse_response(rate, effect, source_rate=48000)
                self.assertAlmostEqual(20*np.log10(wet.std()), level, delta=.35)

    def test_corpus_impulse_and_midi_release(self):
        effect = corpus(insert(MidiPitch=True, MidiGate=True, Decay=.58, DecayOnNoteOff=.5,
                               **{"SideChain/RoutedInput/Routable/Target": "MidiIn/Track.5/PostFxOut"}), 120)
        keys = strip("MidiTrack5", direct=False)
        keys.update(midi=[], notes=[(55, 120, 0, 1.1), (66, 120, 0, 1.1)])
        for rate in (44100, 48000):
            wet = self.impulse_response(rate, effect, keys)
            # The highest held key wins. Compare 50 ms windows straddling note-off.
            spectrum = abs(np.fft.rfft(wet))
            self.assertGreater(spectrum[740], spectrum[392]*20)
            # The fourth Beam mode exposes small pitch errors over this sustained note.
            self.assertAlmostEqual((6600+np.argmax(spectrum[6600:6620]))/2, 3306.87, delta=.3)
            windows = wet[rate//2:rate*4//5].reshape(6, -1)
            np.testing.assert_allclose(20*np.log10(windows.std(axis=1)),
                                       [-65.9, -71.4, -83.3, -94.8, -106.2, -117.4], atol=3)
