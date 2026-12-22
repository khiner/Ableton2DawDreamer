"""Portable mallet voices, drum slots, and parallel audio branches."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.instruments import ELECTRIC_KNOBS
from ableton2dawdreamer.runtime.impulse import filter_audio, playback, strike
from tests import FIXTURES
from tests.live_set_xml import envelope, field, rack, read, saved_device
from tests.test_device_routing import moved_project
from tests.test_render import render_audio, render_cli


def middle_c_bins(rate, start, stop):
    t = np.arange(round(start*rate), round(stop*rate))
    bins = np.exp(-2j*np.pi*261.625565/rate*np.outer([1, 2], t))*np.hanning(len(t))
    return t, bins


def kit():
    dev = saved_device("InstrumentImpulse", dict(On=True, GlobalTime=0, GlobalPitch=0,
                                                 GlobalVolume=0, LinkVoices7and8=True))
    for i in range(8):
        field(dev, f"VolumeSolo.{i}", False)
        if i < 6:
            continue
        field(dev, f"TabSample.{i}/Value/SampleRef/FileRef/RelativePath", "hit.wav")
        for key, val in dict(TabAlpha=0, TabOmega=48000, VolumeMute=False, StartStart=0, StartSoft=False,
                             StartTune=0, StartVelocity=0, StartRandom=0, StartStretch=0,
                             StartStretchVel=0, StartStretchType=False, DecaySatOn=False, FilterOn=False,
                             DecayDecay=2000, DecayDecayType=False, VolumePan=0, VolumePanVel=0,
                             VolumePanRand=0, VolumeVolume=0, VolumeVolumeVel=0).items():
            field(dev, f"{key}.{i}", val)
    return dev


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.tree = read(FIXTURES / "devices/Utility.als")
        self.track = self.tree.find(".//MidiTrack")
        self.devices = self.track.find("DeviceChain/DeviceChain/Devices")
        self.output = self.folder / "mix.wav"

    def test_parallel_audio_rack_on_main(self):
        utility = self.devices[1]
        self.devices.remove(utility)
        main = self.tree.find(".//MainTrack")
        group = rack((.2, []), (1, [rack((.5, [utility]))]), (1, []))
        last = group.find("Branches")[-1]
        for point in last.find("BranchSelectorRange"):
            point.set("Value", "1")
        main.find("DeviceChain/DeviceChain/Devices").append(group)
        project, song = moved_project(self.folder, self.tree)
        song["main"]["effects"].clear()
        for rate in (44100, 48000):
            dry = render_audio(song, rate, tail=0)
            stems = self.folder / str(rate)
            render_cli(project, self.output, rate, "--tail", "0", "--mix-stems", stems)
            wet = sf.read(self.output)[0]
            np.testing.assert_allclose(wet, .5*dry, atol=1e-6)
            np.testing.assert_allclose(sum(sf.read(p)[0] for p in stems.glob("*.wav")), wet, atol=1e-6)

    def piano(self, **settings):
        knobs = dict.fromkeys(ELECTRIC_KNOBS, .5)
        knobs.update(On=True, MalletNoiseAmount=0, DamperAmount=0, KeyboardTranspose=12, PickupModel=0)
        self.devices[:] = [saved_device("LoungeLizard", knobs | settings, manual=True)]
        return self.devices[0]

    def test_electric_volume_automation_and_bend(self):
        piano = self.piano(Polyphony=0, PitchBendRange=1, PickupSymmetry=.85)
        envelope(self.track, piano, "Volume", 771234, "FloatEvent", [(0, .5), (2, .5), (2, 0)])
        project, song = moved_project(self.folder, self.tree)
        track = song["tracks"][0]
        for rate in (44100, 48000):
            render_cli(project, self.output, rate, "--tail", "0")
            y = sf.read(self.output)[0]
            self.assertGreater(y[:rate].std(), .002)
            self.assertLess(abs(y[rate+256:]).max(), 1e-6)
        track["notes"] = [(69, 90, 0, 2), (69, 90, 1, 1)]
        patch = track["instrument"]
        patch["automation"].clear()
        track["midi_controllers"] = {"pitch_bend": [[0, 1], [2, 1]]}
        bent = render_audio(song, 48000, tail=.1)
        for section in np.split(bent[:48000, 0], 2):
            self.assertAlmostEqual(np.argmax(abs(np.fft.rfft(section)))*2, 880, delta=2)

    def piano_song(self, notes, **settings):
        self.piano(Polyphony=30, PitchBendRange=1/6, **settings)
        _, song = moved_project(self.folder, self.tree)
        song["tracks"][0].update(notes=notes, sends={})
        return song

    def test_electric_repeated_strike_phase(self):
        song = self.piano_song([(60, 90, .25, 1.5), (60, 90, 2.25, 1.5)], ForkTineVolume=0)
        # At 44.1 kHz Live's 44-frame tick puts the second strike 12 frames early.
        for rate, starts in [(44100, (5532, 49620)), (48000, (6032, 54032))]:
            x = render_audio(song, rate, frames=2*rate)[:, 0]
            t, bins = middle_c_bins(rate, .175, .295)
            first, second = bins @ x[t[:, None] + starts]
            # Live's second partial trails twice the fundamental's phase by about 122 degrees.
            self.assertAlmostEqual(np.angle(second[1]/second[0], deg=True), 0, delta=2)
            self.assertAlmostEqual(np.angle(second[0]/first[0]**2, deg=True), -122, delta=20)

    def hammer_sweep(self, velocities, **settings):
        notes = [(60, v, .25 + 2*i, 1.5) for i, v in enumerate(velocities)]
        song = self.piano_song(notes, Volume=.45, ForkTineVolume=0, **settings)
        song["tracks"][0]["level"] = .27
        return song

    def test_electric_hammer_response(self):
        song = self.hammer_sweep([35, 56, 70, 84, 90, 101, 115, 127])
        controls = song["tracks"][0]["instrument"]["controls"]
        # Live velocity sweep level and final strike's second harmonic phase.
        for rate, soft, firm in ((44100, -86, 133), (48000, -113, 107)):
            t, bins = middle_c_bins(rate, .235, .555)
            for stiffness, phase, level in ((.25, soft, -57.96), (.58, firm, -37.38)):
                controls["malletStiffness"] = stiffness
                x = render_audio(song, rate, frames=9*rate)[:, 0]
                self.assertAlmostEqual(20*np.log10(x.std()), level, delta=1.5)
                harmonic = bins[1] @ x[t+round(7.125*rate)]
                self.assertAlmostEqual(np.angle(harmonic, deg=True), phase, delta=8)

    def test_electric_soft_strikes(self):
        # Low drive and an off-center pickup isolate the hammer's velocity response.
        song = self.hammer_sweep([20, 60, 90, 127], ForkToneBarVolume=.125,
                                 PickupModel=1, PickupAmpIn=.125, PickupSymmetry=.625)
        for rate in (44100, 48000):
            strikes = render_audio(song, rate, frames=4*rate)[:, 0].reshape(4, rate)
            sustain = strikes[:, round(.21*rate):round(.65*rate)]
            np.testing.assert_allclose(20*np.log10(sustain.std(axis=1)), [-71.5, -65, -60.45, -55.1], atol=.5)

    def test_electric_bass_at_full_pickup_offset(self):
        song = self.piano_song([(36, 90, .25, 1.5)], ForkTineVolume=0, PickupSymmetry=1)
        for rate in (44100, 48000):
            x = render_audio(song, rate, frames=rate)[:, 0]
            i = round(.36*rate) + np.arange(round(.32*rate))
            bins = np.exp(-2j*np.pi*65.406/rate*np.outer([1, 2, 3], i))
            harmonics = abs(bins @ (np.hanning(len(i))*x[i]))
            # The low fork stays on one side of the pole at full offset.
            np.testing.assert_allclose(20*np.log10(harmonics[1:]/harmonics[0]), [-30.4, -23.7], atol=3)

    def test_electric_pickup_harmonics(self):
        song = self.piano_song([(60, 127, .25, 2.5)])
        track = song["tracks"][0]
        for rate in (44100, 48000):
            for symmetry, peak, level in ((.5, 523, -22.27), (1, 261.5, -22.31)):
                track["instrument"]["controls"]["pickupSymmetry"] = symmetry
                x = render_audio(song, rate, frames=2*rate)[:, 0]
                self.assertAlmostEqual(np.argmax(abs(np.fft.rfft(x)))/2, peak, delta=.5)
                self.assertAlmostEqual(20*np.log10(x.std()), level, delta=1.5)
                if symmetry == .5:
                    self.assertAlmostEqual(np.argmax(abs(x)>1e-7), 5532 if rate == 44100 else 6032, delta=2)
                    release = x[round(1.45*rate):round(1.5*rate)]
                    self.assertAlmostEqual(10*np.log10(np.mean(release**2)), -70.7, delta=3)

        # Live's fundamental relative to the second harmonic late in the strike.
        track["notes"] = [(60, 114, .25, 2.5)]
        controls = track["instrument"]["controls"]
        controls.update(forkTineVolume=0, forkToneBarDecay=.25, pickupDistance=.8, pickupAmpIn=.52)
        for rate in (44100, 48000):
            t, bins = middle_c_bins(rate, .785, .865)
            for model, levels in enumerate([(-14.29, -9.23), (-8.19, -3.07)]):
                for symmetry, level in zip((.125, .25), levels):
                    controls.update(pickupModel=model, pickupSymmetry=symmetry)
                    first, second = abs(bins @ render_audio(song, rate, frames=rate)[t, 0])
                    self.assertAlmostEqual(20*np.log10(first/second), level, delta=.75)

    def pads(self, audio):
        source = self.folder / "source"
        source.mkdir()
        sf.write(source / "hit.wav", audio, 48000, subtype="FLOAT")
        self.devices[:] = [kit()]
        return self.devices[0]

    def test_impulse_filter_levels(self):
        pads = self.pads(.12*np.random.default_rng(928).normal(size=(24000, 2)))
        field(pads, "VolumeMute.7", True)
        for name, value in dict(TabOmega=24000, FilterOn=True, FilterType=0, FilterFreq=12000,
                                FilterQ=5, FilterVelocity=0, FilterRandom=0).items():
            field(pads, name + ".6", value)
        project, song = moved_project(self.folder, self.tree)
        track = song["tracks"][0]
        track.update(notes=[(71, 84, .25, .5)], sends={})
        controls = track["instrument"]["chains"][0]["instrument"]["controls"]
        # Stereo RMS across a three-beat Live export, in filter menu order.
        for rate, levels in [(44100, [-32.68, -30.92, -29.51, -34.14, -36.23, -33.44, -35.47]),
                             (48000, [-29.38, -29.30, -26.36, -30.26, -30.91, -28.77, -34.07])]:
            for mode, expected in enumerate(levels):
                controls["filter"] = mode
                audio = render_audio(song, rate, frames=3*rate//2, root=project)
                measured = 10*np.log10(np.mean(audio**2))
                self.assertAlmostEqual(measured, expected, delta=.2 if rate == 44100 else .03)

        # Soft attack into drive, then band-pass and a short Trigger decay.
        controls.update(soft=True, drive=14, filter=3, hz=2250, q=2.5, decay=150)
        noise = .12*np.random.default_rng(88).normal(size=(24000, 2))
        for rate, level in [(44100, -38.958), (48000, -39.000)]:
            hit = strike(noise, 48000, rate, controls, 84, .25, np.random.default_rng(0), rate)
            self.assertAlmostEqual(10*np.log10(np.sum(hit**2)/(3*rate)), level, delta=.05)

    def test_impulse_playback_clock(self):
        # Live phase advance in frames at 400–500 ms, resampled or pitched up.
        source = np.sin(2*np.pi*np.arange(48000)[:, None]*[440, 550]/48000 + [.8, .5])
        for rate, pitch, advance in [(44100, 0, 8.685), (48000, 3, 2.142)]:
            ratio = 2**(pitch/12)
            audio = playback(source, 48000, rate, 0., pitch, rate//2)
            t = np.arange(4*rate//10, rate//2)
            omega = 2*np.pi*440*ratio/rate
            reference = np.hanning(len(t))*1j*np.exp(-1j*(omega*t+.8))
            self.assertAlmostEqual(np.angle(audio[t, 0] @ reference)/omega, advance, delta=.75)

    def test_impulse_stretch_and_filter_ringout(self):
        # Live aligns the left channel. The same splices shift an unrelated right tone.
        t = np.arange(48000)/48000
        stereo = np.sin(2*np.pi*t[:, None]*[440, 550] + [.8, .5])
        for rate in (44100, 48000):
            for stretch, right in [(-.5, 569), (.5, 557)]:
                y = playback(stereo, 48000, rate, 0., 0, rate, stretch)
                peaks = np.argmax(abs(np.fft.rfft(y, rate, axis=0)), axis=0)
                np.testing.assert_allclose(peaks, [440, right], atol=1)
            for mode, hz, q in ((3, 15, .29), (5, 12000, 1)):
                y = filter_audio(np.ones((1, 2)), mode, hz, q, rate, np.inf)
                self.assertLess(abs(y[-4:]).max(), 1e-6)

    def test_impulse_noise_stretch(self):
        # Live lengths and stereo samples halfway through each hit, gain and decay removed.
        for sr, seed, rate, hits in [
            (44100, 591, 44100, [(-1, 3798, .06626, .14553), (-0.4, 8422, .11525, -.02089), (1, 139830, .08888, .02514)]),
            (48000, 1337, 48000, [(-1, 3712, .04655, -.03247), (-0.4, 9362, -.02699, -.11805), (1, 152142, -.41769, -.01842)]),
            (44100, 591, 48000, [(-1, 4102, .15319, -.03914), (1, 152133, .12193, -.09375)]),
            (48000, 1337, 44100, [(-1, 3439, .12459, -.0125), (1, 139703, .025, -.2)]),
        ]:
            noise = .14*np.random.default_rng(seed).normal(size=(int(.396*sr), 2))
            for stretch, length, left, right in hits:
                y = playback(noise, sr, rate, 0., 0, 4*rate, stretch)
                self.assertEqual(len(y), length)
                np.testing.assert_allclose(y[length//2], [left, right], atol=5e-5)

    def test_impulse_master_moves_while_pad_volume_stays_at_strike(self):
        pads = self.pads(.24*np.sin(2*np.pi*440*np.arange(48000)/48000))
        for i, name in enumerate(("GlobalVolume", "VolumeVolume.6")):
            envelope(self.track, pads, name, 783110+i, "FloatEvent", [(0, 0), (.5, 0), (.5, -12)])
        project, song = moved_project(self.folder, self.tree)
        song["tracks"][0].update(notes=[(71, 127, 0, 1)], sends={})
        for rate in (44100, 48000):
            audio = render_audio(song, rate, root=project)[:, 0]
            # Remove the two-second exponential decay across adjacent windows.
            before, after = np.split(audio[rate//5:3*rate//10], 2)
            self.assertAlmostEqual(20*np.log10(after.std()/before.std()), -12-2.11, delta=.05)

    def test_linked_impulse_slots_after_source_removal(self):
        pads = self.pads(.24*np.sin(2*np.pi*440*np.arange(48000)/48000))
        envelope(self.track, pads, "StartTune.7", 783112, "FloatEvent", [(0, 0), (.5, 12), (1, 0)])
        project, song = moved_project(self.folder, self.tree)
        self.assertEqual(len(list((project / "samples").iterdir())), 1)
        track = song["tracks"][0]
        track["notes"] = [(71, 127, 0, .1), (72, 127, .5, .1)]
        track["sends"].clear()
        for rate in (44100, 48000):
            audio = render_audio(song, rate, root=project)
            for i, freq in enumerate((440, 880)):
                frames = audio[rate*i//4+rate//20:rate*(i+1)//4, 0]
                spectrum = abs(np.fft.rfft(frames))
                self.assertAlmostEqual(np.argmax(spectrum)*5, freq, delta=1)
                if i:
                    self.assertLess(spectrum[88], .01*spectrum[176])
            # Live 12.4.17, neutral pan, two-second Trigger decay.
            self.assertAlmostEqual(20*np.log10(audio[rate//8:rate//4, 0].std()), -26.06, delta=.05)
