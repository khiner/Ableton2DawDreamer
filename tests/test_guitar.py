"""String excitation, amplifier and speaker response, and a portable signal chain."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from ableton2dawdreamer.audio_effects import parse_effect
from ableton2dawdreamer.tension import KNOBS, MODULATIONS, SWITCHES, tension
from tests.live_set_xml import envelope, insert, read, saved_device
from tests.test_device_routing import moved_project
from tests.test_effects import RATES, process
from tests.test_mix_stems import strip
from tests.test_render import ROOT, render_audio, render_cli


AMP = dict(On=True, AmpType=2, Gain=5, Volume=5, Bass=5, Middle=5, Treble=5,
           Presence=5, DryWet=1, DualMono=True)
CAB = dict(On=True, CabinetType=1, MicrophonePosition=0, MicrophoneTypeSwitch=False,
           DryWet=1, DualMono=True)


def string_settings(**changes):
    controls = dict.fromkeys(KNOBS, .5)
    controls.update(On=True, Polyphony=2, KeyboardUnisonToggle=False, KeyboardError=0, KeyboardPriority=2,
                    KeyboardUnisonDelay=0, KeyboardDetune=0, KeyboardFineTune=.5, KeyboardStretch=.5,
                    Transpose=0, Octave=0, PortamentoToggle=False, PortamentoProportional=True,
                    PitchBendRange=2, ExcitatorType=3, ExcitatorVelocity=.55, GeoExcitatorPosition=.35,
                    StringDecay=.55, StringDecayRatio=.2, StringInharmonicity=0, VibratoModWheel=0,
                    BodySize=2, BodyType=0, BodyLevel=4/9, FilterType=0, LFOWaveShape=0, LFOSync=16, LFOSyncToggle=1,
                    LFODelay=0, LFOFadeIn=0, DamperGated=True, GeoDamperAbsolute=False,
                    GeoExcitatorAbsolute=False, FilterEnvelopeAttackMod=0, FilterEnvelopeAmpMod=0)
    controls.update({name+"Toggle": name == "Excitator" for name in SWITCHES})
    controls.update(dict.fromkeys(MODULATIONS, 0))
    for i in (1, 2):
        controls[f"ChannelPressureTarget{i}"] = controls[f"ChannelPressureRange{i}"] = 0
    return controls | changes


def strings(rate, notes, end, tail=0, **settings):
    dev = saved_device("StringStudio", string_settings(**settings))
    track = dict(strip("Keys"), instrument=tension(dev, 120), midi=[], notes=notes)
    song = dict(tracks=[track], main=strip("Main"), returns=[], tempo=120, end=end)
    return render_audio(song, rate, tail=tail)


def string_note(rate, key=60, velocity=100, *, end=4, **settings):
    return strings(rate, [[key, velocity, .25, 2.5]], end, **settings)[:, 0]


def level_db(x, rate, start=.15, end=1.35):
    """RMS level in a time window, by default the held part of a single note."""
    return 10*np.log10(np.mean(x[round(start*rate):round(end*rate)]**2))


def levels_db(x, rate, *windows):
    return np.array([level_db(x, rate, start, end) for start, end in windows])


def spectrum(x, rate, start, end):
    """Return Hann-windowed magnitudes at integer frequencies in Hz."""
    y = x[round(start*rate):round(end*rate)]
    return abs(np.fft.rfft(y*np.hanning(len(y)), rate))


class GuitarTests(unittest.TestCase):
    def test_excitation_and_pitch(self):
        for rate in RATES:
            for i, level in enumerate((-30, -21, -21, -31)):
                x = string_note(rate, end=3, tail=.75, ExcitatorType=i,
                                ExcitatorVelocity=.33 if i == 0 else .55)
                self.assertAlmostEqual(level_db(x, rate, .14, .24), level, delta=4)
                peaks = abs(np.fft.rfft(x[rate//8:rate], rate*2))
                self.assertAlmostEqual((peaks[480:560].argmax()+480)/2, 261.63, delta=1.3)
                self.assertLess(abs(x[-rate//8:]).max(), 1e-5)

            # Live's pluck loses only 2.4 dB in the first 12 ms after
            # key-up, then reaches the faster release decay.
            x = string_note(rate, GeoExcitatorPosition=.72, ExcitatorParameterX=.49,
                            ExcitatorVelocity=.79, ExcitatorDamping=.55, ExcitatorStiffness=.78,
                            StringDecay=.78, StringDecayRatio=.7, StringDamping=.91,
                            StringInharmonicity=.5, BodyLevel=.18)
            levels = levels_db(x, rate, (1.35, 1.372), (1.375, 1.387), (1.387, 1.407))
            np.testing.assert_allclose(levels[1:] - levels[0], [-2.4, -13.6], atol=1)

            # At this speed the bow slips without setting the string in motion.
            bow = strings(rate, [[62, 96, 0, .5]], .5, ExcitatorType=0, ExcitatorVelocity=.55)
            self.assertFalse(bow.any())

    def test_string_tracking_changes_loss_per_octave(self):
        # Fundamental decay rates measured from separate held notes in Live.
        rate = 48000
        settings = dict(ExcitatorType=1, ExcitatorParameterX=.45, ExcitatorStiffness=.55,
                        ExcitatorDamping=1, ExcitatorVelocity=.5, GeoExcitatorPosition=.15,
                        StringDecay=.67, StringDecayRatio=.18, StringDamping=.76)
        for key, depth, expected in ((48, .50, 4.34), (48, .65625, 12.0), (72, -.5, 4.38)):
            x = string_note(rate, key=key, velocity=82, end=1.5, StringDecayKbdMod=depth, **settings)
            hz = 440*2**((key-69)/12)
            i = np.arange(round(8*rate/hz))
            kernel = np.hanning(len(i))*np.exp(-2j*np.pi*hz*i/rate)
            a, b = (abs(kernel @ x[round(rate*t)+i]) for t in (.16, .36))
            self.assertAlmostEqual(np.log(a/b)/.2, expected, delta=.12)

    def test_fractional_hammer_velocity(self):
        settings = dict(ExcitatorType=1, ExcitatorVelocity=.36, ExcitatorVelocityVelMod=.68,
                        ExcitatorStiffness=.6, ExcitatorParameterX=.5, BodyLevel=.18)
        levels = [level_db(string_note(48000, velocity=v, end=1, **settings), 48000, .14, .24)
                  for v in (54, 54.4, 55)]
        self.assertGreater(levels[1], levels[0])
        self.assertLess(levels[1], levels[2])

    def test_tension_contact_after_silence(self):
        hammer = dict(ExcitatorType=1, ExcitatorVelocity=.6, ExcitatorParameterX=.42,
                      ExcitatorStiffness=.68, ExcitatorDamping=.68, BodyLevel=.2, StringDecayRatio=.75)
        notes = [[60, 100, beat, .32] for beat in (.25, 8.02, 16.8)]
        for rate, frames in ((44100, [5523, 176814, 370414]), (48000, [5981, 192461, 403181])):
            x = strings(rate, notes, 18, **hammer)[:, 0]
            # The clock keeps its phase across the two long rests.
            for frame in frames:
                window = x[frame-100:frame+100]
                onset = np.flatnonzero(abs(window) > 1e-7)
                self.assertAlmostEqual(onset[0], 100, delta=2)

    def test_repeated_plucks_retain_string_motion(self):
        notes = [[60, 90, .25 + 1.25*i, .6] for i in range(4)]
        # Live's fourth strike reinforces the remaining vibration at 44.1 kHz.
        for rate, change in ((44100, .76), (48000, -.14)):
            x = strings(rate, notes, 5, StringDecay=.839445, StringDamping=.831194,
                        GeoExcitatorPosition=.748111, ExcitatorVelocity=.420969)[:, 0]
            first = x[round(.15*rate):round(.35*rate)]
            fourth = x[round(2.025*rate):round(2.225*rate)]
            self.assertAlmostEqual(20*np.log10(fourth.std()/first.std()), change, delta=.1)

    def test_pitch_dependent_damping_and_unison(self):
        for rate in RATES:
            note = partial(string_note, rate, end=3, StringDecay=.75, KeyboardUnison=0)

            def levels(key, **settings):
                return levels_db(note(key, **settings), rate, (.16, .26), (.46, .56))

            # Live attenuation over 270 ms for the first four partials of middle C.
            x = string_note(rate, StringDecay=.53, StringDamping=.5, BodyLevel=.25,
                            GeoExcitatorPosition=.34, ExcitatorVelocity=.58, ExcitatorParameterX=.55,
                            ExcitatorStiffness=.7, ExcitatorDamping=.52)

            def partials(t):
                return spectrum(x, rate, t, t+.1)[[262, 523, 785, 1047]]

            np.testing.assert_allclose(20*np.log10(partials(.45)/partials(.18)),
                                       [-11.58, -13.06, -15.53, -18.96], atol=.05)
            bass = levels(45)
            high = levels(76)
            self.assertAlmostEqual(bass[1]-bass[0], -3.38, delta=.6)
            self.assertAlmostEqual(high[1]-high[0], -11.1, delta=.8)
            np.testing.assert_allclose(levels(45, KeyboardUnisonToggle=True)-bass, 6.02, atol=.05)
            np.testing.assert_array_equal(levels(45, DamperDamping=.1, DamperGated=False), bass)

            # A disabled bow must let the damper strike decay freely.
            pad = dict(ExcitatorToggle=False, DamperToggle=True, DamperMass=.55,
                       DamperStiffness=.62, DamperDamping=.57)
            np.testing.assert_array_equal(levels(54, ExcitatorType=0, **pad), levels(54, **pad))

            # With Gate off the pad stays on the string throughout the note.
            for position, resistance, expected in ((.3, .57, [-56.6, -77.2]), (.62, .1, [-42.65, -52.7])):
                damped = levels(60, DamperToggle=True, DamperGated=False, DamperMass=.6,
                                DamperVelocity=.36, DamperStiffness=.62, DamperDamping=resistance,
                                GeoDamperPosition=position, StringDamping=.69, StringDecayRatio=.05, BodyLevel=.27)
                np.testing.assert_allclose(damped, expected, atol=1.5)

            # A slow pad lift still takes energy out of the initial pluck.
            pluck = dict(StringDecay=.98, StringDamping=.4, StringDecayRatio=.1, StringInharmonicity=.1,
                         ExcitatorVelocity=.72, ExcitatorParameterX=.68, ExcitatorDamping=.95,
                         ExcitatorStiffness=.39, GeoExcitatorPosition=.425, BodyLevel=.15)
            lifted = levels(60, **pluck, DamperToggle=True, DamperVelocity=.05, DamperMass=.67,
                            DamperStiffness=.6, DamperDamping=.9, GeoDamperPosition=.95)
            np.testing.assert_allclose(lifted-levels(60, **pluck), [-3, -4.6], atol=1)

            # Live A2 attacks. A light hammer gives a shorter, sharper pulse.
            for mass, gain, crest in ((.23, 8.2, 18.3), (.82, 1.2, 9.2)):
                hammer = dict(ExcitatorType=1, ExcitatorParameterX=mass, ExcitatorStiffness=.68,
                              ExcitatorVelocity=.64, ExcitatorDamping=.66, GeoExcitatorPosition=.55,
                              StringDecay=.77, StringDamping=.69, BodyLevel=.18)
                bass = note(45, **hammer)
                attack = bass[round(.124*rate):round(.165*rate)]
                self.assertAlmostEqual(10*np.log10(np.max(attack**2)/np.mean(attack**2)), crest, delta=1.5)
                change = level_db(note(77, **hammer), rate, .16, .26) - level_db(bass, rate, .16, .26)
                self.assertAlmostEqual(change, gain, delta=2)

            # Negative velocity modulation can push mass below the knob minimum.
            x = note(60, ExcitatorType=1, ExcitatorParameterX=.67, ExcitatorParameterXVelMod=-1,
                     ExcitatorVelocity=.41, ExcitatorStiffness=.87, ExcitatorDamping=.6,
                     StringDecay=.58, StringDamping=.55, BodyLevel=.12)
            self.assertAlmostEqual(level_db(x, rate, .125, .15), -104.9, delta=3)

    def test_resonant_body_outlasts_short_string_release(self):
        body = dict(StringDecayRatio=1, BodyToggle=True, BodyType=3, BodySize=4,
                    BodyDecay=1, BodyMix=1, BodyLowCut=0, BodyHighCut=0)
        for rate in RATES:
            auto, longer = (strings(rate, [[33, 115, 0, 1]], 1, tail, **body) for tail in (None, 7))
            # Live's peak half a second after key-up is about -92 dBFS.
            self.assertAlmostEqual(20*np.log10(abs(auto[rate:]).max()), -92, delta=6)
            np.testing.assert_array_equal(auto, longer[:len(auto)])
            self.assertLess(abs(longer[len(auto):]).max(), 1e-6)

    def test_string_geometry(self):
        for rate, decay in zip(RATES, (-35.45, -11.23)):
            note = partial(string_note, rate)
            # Moving the hammer along the string changes the travel time
            # of the first wave to the bridge.
            x = note(key=54, velocity=103, ExcitatorType=1, ExcitatorParameterX=.45,
                     ExcitatorStiffness=.55, ExcitatorVelocity=.59, GeoExcitatorPosition=.4,
                     GeoExcitatorKbdModulation=-.55, StringDamping=.65, StringDecay=.78, BodyLevel=.11)
            onset = np.flatnonzero(abs(x) > abs(x).max()*1e-7)[0]
            self.assertAlmostEqual(onset, 5542 if rate == 44100 else 6000, delta=2)

            # A low A plucked near the middle of the string.
            x = note(key=45, GeoExcitatorPosition=.52504, ExcitatorParameterX=.34824,
                     ExcitatorVelocity=.9445, ExcitatorDamping=.74949, StringDamping=.65,
                     StringDecay=.78, BodyLevel=.11)
            self.assertAlmostEqual(level_db(x, rate),
                                   -54.88 if rate == 44100 else -54.47, delta=.25)

            # At full velocity depth a fast pick clears the string in one step.
            x = note(GeoExcitatorPosition=.5, ExcitatorParameterX=.34, ExcitatorStiffness=.38,
                     ExcitatorVelocity=.35, ExcitatorVelocityVelMod=1, ExcitatorDamping=.96,
                     StringDamping=.6, StringDecay=.68, BodyLevel=.16)
            self.assertFalse(x.any())

            # A seated pad falls closer to a node of the fifth partial
            # at 48 kHz. Compare decay over 720 ms as measured in Live.
            x = note(ExcitatorType=1, GeoExcitatorPosition=.35, DamperToggle=True, DamperGated=False,
                     GeoDamperPosition=.62, DamperMass=1, DamperStiffness=.85, DamperDamping=.325,
                     StringInharmonicity=.36, StringDecay=.75, StringDamping=.71, BodyLevel=.14)

            def fifth(start):
                return spectrum(x, rate, start, start+.3)[1310:1323].max()

            self.assertAlmostEqual(20*np.log10(fifth(.88)/fifth(.16)), decay, delta=2)

            # A pickup beside the pad hears the lift before a wave
            # can travel out to the exciter and back.
            x = note(ExcitatorToggle=False, DamperToggle=True, DamperVelocity=.4,
                     DamperMass=.56, DamperStiffness=.49, DamperDamping=.43, GeoDamperPosition=.41,
                     PickupToggle=True, PickupPosition=.39, StringDamping=.53,
                     StringInharmonicity=.125, BodyLevel=.2)
            self.assertLess(x[:round(.125*rate)+12].min(), -.004)

            # Wide unison adds a fifth above the played note.
            x = note(KeyboardUnisonToggle=True, KeyboardUnison=0, KeyboardDetune=.921875,
                     StringDecay=.9, BodyLevel=.12)
            peaks = spectrum(x, rate, .25, 1)
            self.assertAlmostEqual(peaks[:330].argmax(), 262, delta=1)
            self.assertAlmostEqual(330+peaks[330:500].argmax(), 392, delta=2)

    def test_tension_keyboard(self):
        pluck = dict(GeoExcitatorPosition=.34, ExcitatorParameterX=.54, ExcitatorDamping=.6,
                     ExcitatorStiffness=.61, StringDamping=.6, StringDecay=.9, StringDecayRatio=.6, BodyLevel=.15)
        for rate in RATES:
            # Live starts fresh voices at middle C. Proportional shortens the six-semitone slide.
            for proportional, expected in ((False, [340, 362]), (True, [353, 368])):
                x = string_note(rate, 66, **pluck, PortamentoToggle=True, PortamentoLegato=False,
                                PortamentoTime=.6, PortamentoProportional=proportional)
                peaks = [spectrum(x, rate, t, t+.05).argmax() for t in (.2, .3)]
                np.testing.assert_allclose(peaks, expected, atol=2)

            # Mono Legato skips the first slide and still strikes the second key.
            x = strings(rate, [[66, 100, .25, 1.5], [72, 100, 1.5, 2]], 4, **pluck,
                        Polyphony=0, PortamentoToggle=True, PortamentoLegato=True, PortamentoTime=.55)[:, 0]
            self.assertAlmostEqual(spectrum(x, rate, .2, .25).argmax(), 370, delta=1)
            self.assertAlmostEqual(spectrum(x, rate, .8, .85).argmax(), 508, delta=2)
            self.assertAlmostEqual(level_db(x, rate, .78, .82), -34.5, delta=.3)

            # Keyboard Error raises the pitch independently on successive strikes.
            notes = [[60, 100, 2*i, 1.7] for i in range(8)]
            x = strings(rate, notes, 16, **pluck, KeyboardError=1, Polyphony=0, PortamentoLegato=False)[:, 0]
            # The second harmonic sometimes dominates. Track the fundamental near middle C.
            peaks = [240 + spectrum(x, rate, i+.1, i+.8)[240:285].argmax() for i in range(8)]
            self.assertTrue(262 <= min(peaks) < max(peaks) <= 265, peaks)

    def test_string_modulation(self):
        for rate in RATES:
            note = partial(string_note, rate, GeoExcitatorPosition=.37,
                           ExcitatorVelocity=.62, ExcitatorParameterX=.69, ExcitatorStiffness=.73,
                           ExcitatorDamping=.65, StringDamping=.52, StringDecay=.98, BodyLevel=.18)

            def fundamental(x, t):
                start = round((t+.1)*rate)  # 50 ms centered at t after note-on
                y = x[start:start+rate//20]
                return np.dot(y*np.hanning(len(y)), np.exp(-2j*np.pi*261.62*np.arange(len(y))/rate))

            def pitch(x, t, interval):
                ratio = fundamental(x, t+interval/2)/fundamental(x, t-interval/2)
                rotation = 2*np.pi*261.62*interval
                return 1200*np.log2(1+np.angle(ratio*np.exp(-1j*rotation))/rotation)

            # A half-scale delay leaves the first half-second unmodulated in Live.
            vibrato = partial(note, VibratoToggle=True, VibratoSpeed=.5, VibratoError=0, VibratoFadeIn=0)
            x = vibrato(VibratoAmount=.6, VibratoDelay=.5)
            cents = [pitch(x, t, .02) for t in (.43, .53, .62, .72)]
            np.testing.assert_allclose(cents, [0, -12.8, 13, -13], rtol=0, atol=1)

            # At full depth only the upward swing runs out of bridge travel.
            # A shorter phase interval avoids wrapping on the downward swing.
            x = vibrato(VibratoAmount=1, VibratoDelay=0)
            expected = (117.7, -200.8, 112.2) if rate == 44100 else (126.3, -201.8, 117.5)
            np.testing.assert_allclose([pitch(x, t, .01) for t in (.24, .34, .60)], expected, atol=1.5)

            dry = note()

            def filter_gain(wave, times, **settings):
                x = note(FilterToggle=True, FilterCutoffFrequency=.326, FilterQFactor=.27,
                         FilterCutoffFrequencyLFOMod=.68, LFOToggle=True, LFOWaveShape=wave, **settings)
                return 20*np.log10([abs(fundamental(x, t)/fundamental(dry, t)) for t in times])

            free = filter_gain(0, (.18, .77, 1.04), LFOSyncToggle=0, LFOSpeed=.74)
            np.testing.assert_allclose(free, [-18.6, -16.6, -16.1], atol=.7)
            # At maximum speed the period is 60 ms. Check successive cycles.
            fast = filter_gain(0, (1.04, 1.10, 1.135), LFOSyncToggle=0, LFOSpeed=1)
            np.testing.assert_allclose(fast, [-1.8, -1.8, -10.5], atol=.8)
            for wave, levels in ((1, (-3.7, -19.7, -3.9)), (2, (-.1, -7.1, -22.5))):
                np.testing.assert_allclose(filter_gain(wave, (.0625, .125, .1875)), levels, atol=1)
            # Random holds a value for a cycle. Smoothed Random moves within it.
            times = [cycle*.25+t for cycle in range(5) for t in (.0625, .1875)]
            held = filter_gain(3, times).reshape(-1, 2)
            smooth = filter_gain(4, times).reshape(-1, 2)
            self.assertGreater(np.ptp(held), 3)
            self.assertLess(np.ptp(held, axis=1).max(), .1)
            self.assertGreater(np.ptp(smooth, axis=1).max(), 3)

            # Live changes the filter on the first whole millisecond tick.
            # Both envelopes pull the cutoff below the dial's 30 Hz minimum.
            def closing(depth):
                return note(FilterToggle=True, FilterCutoffFrequency=.35, FilterQFactor=.32,
                            FilterEnvelopeToggle=True, FilterEnvelopeAttack=.42, FilterEnvelopeSustain=1,
                            FilterCutoffFrequencyEnvMod=depth)

            low, higher = closing(-.7539682388), closing(-.68)
            onset = 5512 if rate == 44100 else 5968
            first_change = np.flatnonzero(abs(low-higher) > 1e-7)[0]
            self.assertEqual(first_change-onset, rate//1000)
            expected = (-75.60, -69.90) if rate == 44100 else (-75.52, -69.82)
            np.testing.assert_allclose([level_db(x, rate, .45, .49) for x in (low, higher)], expected, atol=.05)

    def test_velocity_moves_the_hammer(self):
        for rate, onset, levels in ((44100, 5536, (-31.10, -35.79)), (48000, 5995, (-30.69, -34.34))):
            # At velocity 100, moving the strike toward the bridge brings
            # the first wave forward three frames and damps the sustain.
            for depth, start, db in zip((0, -.109375), (onset, onset-3), levels):
                x = string_note(rate, ExcitatorType=1, BodyLevel=.18,
                                GeoExcitatorPosition=.6746031642, GeoExcitatorVelModulation=depth,
                                ExcitatorVelocity=.6428571343, ExcitatorParameterX=1, ExcitatorDamping=1,
                                ExcitatorStiffness=.29, StringDamping=.5234375, StringDecay=.84)
                self.assertEqual(np.argmax(abs(x)>1e-6), start)
                self.assertAlmostEqual(level_db(x, rate), db, delta=.2)

            # Two saved depths just below a step. Mass stays below
            # the boundary while speed rounds up at float32 precision.
            def strike(depth, speed, exciter=1):
                return string_note(rate, ExcitatorType=exciter,
                                   ExcitatorParameterXVelMod=depth, ExcitatorVelocityVelMod=speed,
                                   ExcitatorParameterX=.48, ExcitatorVelocity=.65, BodyLevel=.17)

            x = strike(.5952380896, .6428571343)
            np.testing.assert_array_equal(x, strike(.595, .643))
            self.assertGreater(abs(x-strike(.596, .642)).max(), .005)
            # At the same saved depth, pick reach rounds up just like speed.
            np.testing.assert_array_equal(strike(.5952380896, .6428571343, 3), strike(.596, .643, 3))

    def test_string_dispersion_and_contact(self):
        for rate, fourth in zip(RATES, (1091, 1084)):
            note = partial(string_note, rate)
            x = note(StringInharmonicity=1, StringDecay=.78, StringDamping=.8,
                     GeoExcitatorPosition=.31, ExcitatorVelocity=.42, ExcitatorParameterX=.4,
                     ExcitatorStiffness=.55)
            peaks = abs(np.fft.rfft(x[rate//8:rate], rate))
            self.assertAlmostEqual(1000+peaks[1000:1150].argmax(), fourth, delta=1)

            # A lightly stopped middle C rings at 245.73 Hz in Live.
            x = note(TerminationToggle=True, TerminationFingerForce=.15, TerminationFretStiffness=0,
                     StringDecay=.86, StringDamping=.75, BodyLevel=.16)
            peaks = spectrum(x, rate, .15, .58)
            self.assertAlmostEqual(220+peaks[220:280].argmax(), 245.73, delta=1)
            self.assertAlmostEqual(level_db(x, rate, .16, .46), -52.5, delta=1)

            # The steep notch retains the full resonance in both sections.
            x = note(FilterToggle=True, FilterType=5, FilterCutoffFrequency=.37, FilterQFactor=.1,
                     StringDamping=.75, StringDecay=.65, StringDecayRatio=.72)
            self.assertAlmostEqual(level_db(x, rate, .15, .45), -43.43, delta=.5)

            # Moving the pickup toward the pick shortens the first
            # wave's travel time. Live frames are relative to MIDI onset.
            for exciter, position, stiffness, frames in (
                (1, .0001, 0, (143, 125)), (1, 1, 0, (68, 43)), (1, 1, .68, (63, 37)),
                (3, .0001, 0, (156, 138)), (3, 1, 0, (81, 56)),
            ):
                x = note(key=48, ExcitatorType=exciter, PickupToggle=True, PickupPosition=position,
                         StringInharmonicity=stiffness, StringDamping=.69, StringDecay=.75,
                         StringDecayRatio=.05, BodyLevel=.27)
                onset = np.flatnonzero(abs(x) > 1e-6)[0]
                self.assertAlmostEqual(onset - round(.125*rate), frames[RATES.index(rate)], delta=1)
                # The pickup hears the direct attack before bridge losses.
                if exciter == 1:
                    attack = 10*np.log10(np.mean(x[onset:onset+8]**2))
                    self.assertAlmostEqual(attack, (-32.28, -31.72)[RATES.index(rate)], delta=.05)
                else:
                    # Moving the pickup shifts arrival and release together.
                    slip = np.diff(x[onset:onset+250]).argmin()
                    self.assertEqual(slip, (187, 203)[RATES.index(rate)])

            # Measure the filter opening at two velocities. Either attack
            # time or peak height alone can respond to a harder stroke.
            for attack, cutoff, depth, levels in (
                (.61, .18, .66, ((-52.8, -65.76), (-52.3, -49.19))),
                (0, .25, .53, ((-50, -58.02), (-43.2, -44.57))),
            ):
                for velocity, expected in zip((32, 96), levels):
                    x = note(velocity=velocity, StringDamping=.78, StringDecay=.96, StringDecayRatio=.08,
                             BodyLevel=.18, FilterToggle=True, FilterCutoffFrequency=cutoff, FilterQFactor=.23,
                             FilterEnvelopeToggle=True, FilterEnvelopeAttack=attack, FilterEnvelopeSustain=1,
                             FilterCutoffFrequencyEnvMod=depth, FilterEnvelopeAttackMod=int(attack > 0),
                             FilterEnvelopeAmpMod=int(attack == 0))
                    # The initial pull is audible even below the fundamental.
                    actual = levels_db(x, rate, (.125, .156), (.225, .325))
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=2)

    def test_pluck_and_pick_position(self):
        for rate in RATES:
            note = partial(string_note, rate)
            # Plucking near one third of the string suppresses the third partial.
            x = note(velocity=91, GeoExcitatorPosition=.08, GeoExcitatorVelModulation=.7,
                     ExcitatorParameterX=.6, ExcitatorStiffness=.72, ExcitatorVelocity=.62,
                     ExcitatorDamping=.51, StringDamping=.65, StringDecay=.78, BodyLevel=.11)
            peaks = spectrum(x, rate, .16, .44)
            self.assertLess(peaks[776:794].max(), .06*peaks[253:270].max())

            # A fast pick at the midpoint gives B3 nearly equal first and third partials in Live.
            x = note(59, GeoExcitatorPosition=.50066, ExcitatorParameterX=.54246,
                     ExcitatorStiffness=.77742, ExcitatorVelocity=.9949, ExcitatorDamping=.62072,
                     StringDamping=.65, StringDecay=.78, BodyLevel=.11)
            peaks = spectrum(x, rate, .145, .187)
            self.assertAlmostEqual(20*np.log10(peaks[681:801].max()/peaks[187:307].max()), -.35, delta=2)

            x = note(ExcitatorParameterX=.4, ExcitatorStiffness=.9, ExcitatorVelocity=.87,
                     ExcitatorDamping=.94, StringDamping=.65, StringDecay=.78, BodyLevel=.11)
            # Locate the abrupt drop when the stiff pick slips off the string.
            attack = x[round(.125*rate):round(.131*rate)]
            self.assertAlmostEqual(np.diff(attack).argmin(), (191, 172)[RATES.index(rate)], delta=8)
            self.assertAlmostEqual(level_db(x, rate), -17.8, delta=2)

            # Velocity pulls the pick toward the bridge on a dark string.
            x = note(velocity=124, GeoExcitatorPosition=.26, GeoExcitatorVelModulation=-.45,
                     ExcitatorParameterX=.62, ExcitatorParameterXVelMod=.48, ExcitatorVelocity=.68,
                     ExcitatorVelocityVelMod=.52, ExcitatorStiffness=.94, ExcitatorDamping=.57,
                     StringDamping=.35, StringDecay=.78, StringInharmonicity=.5, BodyLevel=.18)
            self.assertAlmostEqual(level_db(x, rate), -33.1, delta=3)

    def test_damper_contact(self):
        for rate in RATES:
            note = partial(string_note, rate)
            # A light, stiff pad stays in contact without choking the note.
            seated = partial(note, GeoExcitatorPosition=.54, ExcitatorStiffness=.65, ExcitatorDamping=.6,
                             StringDamping=.36, StringDecay=.83, BodyLevel=.18, DamperToggle=True,
                             DamperGated=False, DamperStiffness=.73, DamperVelocity=.15, GeoDamperPosition=.62)
            x = seated(DamperMass=.24, DamperDamping=.55)
            self.assertAlmostEqual(level_db(x, rate), -49, delta=4)
            for mass, expected in ((.56, -63.3), (.89, -52.6)):
                x = seated(ExcitatorType=1, DamperMass=mass, DamperDamping=.75)
                self.assertAlmostEqual(level_db(x, rate), expected, delta=2)

            # Isolate the lift and return. Live's velocity position
            # control tracks key just like its keyboard control.
            pad = partial(note, ExcitatorToggle=False, DamperToggle=True, DamperVelocity=.64,
                          DamperMass=.55, DamperStiffness=.62, DamperDamping=.57, StringDecayRatio=.05)
            for key, expected, frames, landing in ((54, -14, (58, 72), -22.1), (66, -1.6, (19, 30), -28.5)):
                x = pad(key, GeoDamperPosition=.4, GeoDamperVelModulation=-.55,
                        StringDamping=.65, StringDecay=.78, BodyLevel=.22)
                peaks = spectrum(x, rate, .143, .24)
                fundamental = 440*2**((key-69)/12)
                ratio = peaks[round(4*fundamental)]/peaks[round(fundamental)]
                self.assertAlmostEqual(20*np.log10(ratio), expected, delta=3)
                release = round(1.375*rate)
                impact = abs(x[release:release+200])
                self.assertAlmostEqual(np.argmax(impact > .1*impact.max()), frames[RATES.index(rate)], delta=4)
                self.assertAlmostEqual(level_db(x, rate, 1.395, 1.455), landing, delta=1.5)

            # With the main exciter off, the damper alone strikes twice.
            x = pad(GeoDamperPosition=.62, StringDecay=.75, StringDamping=.69, BodyLevel=.27)
            levels = levels_db(x, rate, (.15, 1.35), (1.375, 1.395))
            np.testing.assert_allclose(levels, [-52, -16], rtol=0, atol=2)

            # A pad against the nut still needs a full trip out and back.
            x = pad(66, 50, GeoDamperPosition=.4, GeoDamperVelModulation=-.82,
                    StringDecay=.78, StringDamping=.65, BodyLevel=.22)
            self.assertAlmostEqual(level_db(x, rate), -72.45 if rate == 44100 else -73.16, delta=.1)

    def test_bow_contact(self):
        for rate in RATES:
            bow = partial(string_note, rate, ExcitatorType=0)
            # Stretch shifts middle C away from the neutral point for bow stiffness.
            x = bow(KeyboardStretch=.8015873, ExcitatorVelocity=.52381,
                    ExcitatorParameterX=.671875, ExcitatorParameterXVelMod=.0546875,
                    ExcitatorStiffness=.555556, ExcitatorStiffnessKbdMod=-.48577,
                    GeoExcitatorPosition=.322835, StringDamping=.5390625,
                    StringInharmonicity=.109375, BodyLevel=.531746)
            self.assertAlmostEqual(level_db(x, rate, .125, .14), -16.91 if rate == 44100 else -17.31, delta=.06)

            # Rounding the string length before positioning the bow moves
            # this attack one frame early and changes the sustained tone.
            x = bow(63, GeoExcitatorPosition=.768, ExcitatorParameterX=.702,
                    ExcitatorStiffness=.493, ExcitatorVelocity=.312, ExcitatorDamping=.4,
                    StringDamping=.406, StringDecay=.598, StringInharmonicity=.132, BodyLevel=.17)
            self.assertEqual(np.argmax(abs(x) > 1e-7), 5533 if rate == 44100 else 5991)
            self.assertAlmostEqual(level_db(x, rate), -45.03 if rate == 44100 else -48.77, delta=2)

            # A slow, stiff bow displaces the string. Letting go produces
            # a second attack even with the damper disabled.
            x = bow(ExcitatorVelocity=.32, ExcitatorParameterX=.58,
                    ExcitatorStiffness=.84, ExcitatorDamping=.4, GeoExcitatorPosition=.52,
                    StringDecay=.73, StringDamping=.7, BodyLevel=.17)
            levels = levels_db(x, rate, (.125, .16), (1.375, 1.45), (1.45, 1.8))
            np.testing.assert_allclose(levels, [-56, -52, -61], rtol=0, atol=4)
            self.assertLess(abs(x[rate//2:rate]).max(), 1e-4)

            # A lightly pressed, stiff bow alternates between grip and slip.
            x = bow(key=47, ExcitatorVelocity=.44309, ExcitatorParameterX=.26613,
                    ExcitatorStiffness=.79749, ExcitatorDamping=.65704, GeoExcitatorPosition=.15819,
                    StringDamping=.85689, StringDecay=.86356, BodyLevel=.22)
            self.assertAlmostEqual(level_db(x, rate, .125, .15), -49.9, delta=.5)
            self.assertAlmostEqual(level_db(x, rate), -45, delta=2.5)

            # On a low string the slow stroke stays below breakaway.
            # Releasing the displaced string is louder than the attack.
            x = bow(key=44, ExcitatorVelocity=.30535, ExcitatorParameterX=.65316,
                    ExcitatorStiffness=.61703, ExcitatorDamping=.64849, GeoExcitatorPosition=.71109,
                    StringDamping=.60737, StringDecay=.72498, BodyLevel=.25)
            levels = levels_db(x, rate, (.125, .15), (.15, 1.35), (1.375, 1.55))
            np.testing.assert_allclose(levels, [-45.8, -63.9, -35.6], rtol=0, atol=.5)

            # Bowing further from the bridge on a dispersive string.
            x = bow(ExcitatorVelocity=.423, ExcitatorParameterX=.61,
                    ExcitatorStiffness=.55, ExcitatorDamping=.63, GeoExcitatorPosition=.73,
                    StringDecay=.72, StringDamping=.65, StringInharmonicity=.94, BodyLevel=.15)
            self.assertAlmostEqual(level_db(x, rate), -46.35, delta=.7)

    def test_hammer_rebound(self):
        for rate in RATES:
            note = partial(string_note, rate)
            # A heavy, lightly damped hammer compresses the string on
            # each strike. The two A2 rebound peaks in Live are within
            # 0.2 dB of one another, so check both independently.
            x = note(key=45, ExcitatorType=2, ExcitatorVelocity=.64382, ExcitatorParameterX=.96086,
                     ExcitatorStiffness=.81, ExcitatorDamping=.14942, GeoExcitatorPosition=.08317,
                     StringDecay=.87, StringDamping=.78, BodyLevel=.16)
            attack = x[round(.125*rate):round(.145*rate)]
            self.assertAlmostEqual(10*np.log10(np.mean(attack**2)), -29.7, delta=2.5)
            for peak in (.805, .829):
                start = round((peak-.012)*rate)
                rebound = abs(x[start:round((peak+.012)*rate)])
                self.assertAlmostEqual((start+rebound.argmax())/rate, peak, delta=.002)
                self.assertAlmostEqual(rebound.max()/abs(attack).max(), .92, delta=.05)

            # Subtract the first strike to isolate the hammer's return.
            def strike_pair(interval, tolerance=.003, **controls):
                hammer, bounce = (note(ExcitatorType=t, StringDamping=.68, StringDecay=.72, **controls)
                                  for t in (1, 2))
                strikes = np.flatnonzero(abs(bounce-hammer) > .05*abs(hammer).max())
                self.assertAlmostEqual(strikes[0]/rate-.125, interval, delta=tolerance)
                return hammer, bounce

            _, bounce = strike_pair(.052, ExcitatorVelocity=.5, ExcitatorDamping=.4, BodyLevel=.18)
            self.assertAlmostEqual(level_db(bounce, rate, .3, .5), -51, delta=2)
            hammer, bounce = strike_pair(.103, ExcitatorVelocity=.5, BodyLevel=.18)
            late = slice(round(.9*rate), round(1.18*rate))
            loss = 10*np.log10(np.sum(bounce[late]**2)/np.sum(hammer[late]**2))
            self.assertAlmostEqual(loss, -15, delta=4)
            strike_pair(.748 if rate == 44100 else .7524, ExcitatorVelocity=.69,
                        ExcitatorStiffness=.32, BodyLevel=.14)
            # The hammer is already falling when the key lifts 1.25 s after launch.
            strike_pair(1.293 if rate == 44100 else 1.306, tolerance=.004, ExcitatorVelocity=.76,
                        ExcitatorStiffness=.32, BodyLevel=.14)

            # At full stiffness the seated head damps the string below
            # -87 dBFS in Live. A fast strike can stay airborne for a second.
            hard = note(ExcitatorType=2, ExcitatorVelocity=.5, ExcitatorStiffness=1,
                        StringDamping=.68, StringDecay=.72, BodyLevel=.18)
            self.assertLess(level_db(hard, rate, .75, 1.25), -82)
            strike_pair(1.03, tolerance=.03, key=61, ExcitatorVelocity=.727, ExcitatorParameterX=.896,
                        ExcitatorStiffness=.68, ExcitatorDamping=.625, GeoExcitatorPosition=.552, BodyLevel=.13)
            strike_pair(.49, tolerance=.03, ExcitatorVelocity=.76, ExcitatorStiffness=.69, BodyLevel=.14)

            # Even with velocity driving both mass and speed to extremes,
            # the hammer must stop driving the output within the automatic tail.
            x = note(velocity=127, tail=None, ExcitatorType=2, ExcitatorVelocity=1,
                     ExcitatorVelocityVelMod=1, ExcitatorParameterX=1, ExcitatorParameterXVelMod=1,
                     ExcitatorDamping=.8, ExcitatorStiffness=.9)
            self.assertLess(abs(x[-rate//100:]).max(), 1e-6)

    def test_clean_amp_drive_and_master(self):
        controls = parse_effect(saved_device("Amp", AMP | dict(AmpType=0, Gain=6)), 120)["controls"]
        for rate in RATES:
            # Live's small-signal Clean response relative to Gain at noon.
            pulse = np.zeros((rate // 4, 2))
            pulse[rate // 20, 0] = .0001

            def response(gain):
                wet = process("amp", pulse, rate, **(controls | {"gain": gain}))
                return np.fft.rfft(wet[:, 0], n=rate)[[100, 523, 8910]]

            noon = response(5)
            self.assertAlmostEqual(20*np.log10(abs(response(.1)[1] / noon[1])), -51.3, delta=1)
            change = response(6.25) / noon
            np.testing.assert_allclose(20*np.log10(abs(change)), [6.93, 8.74, 3.64], atol=.55)
            self.assertAlmostEqual(np.angle(change[-1], deg=True), -20.67, delta=4)

            tone = np.sin(2*np.pi*327*np.arange(rate//4)/rate)
            for level, expected in [(1/128, -59.12), (.5, -22.72)]:
                x = np.column_stack((tone, tone)) * level
                y = process("amp", x, rate, **controls)
                self.assertAlmostEqual(10*np.log10(np.mean(y[rate//10:]**2)), expected, delta=1.25)
                # Live's Clean master reaches 5/3 of its midpoint gain at 6.25.
                louder = process("amp", x, rate, **(controls | {"volume": 6.25}))
                np.testing.assert_allclose(louder, y * (5/3), atol=1e-6)

    def test_heavy_treble_cut_raises_midrange(self):
        for rate in RATES:
            time = np.arange(rate//2)/rate
            wave = .002*np.sin(2*np.pi*740*time)
            x = np.column_stack((wave, wave))
            settings = dict(model=5, gain=1.75, volume=5, wet=1)
            flat = process("amp", x, rate, **settings)
            cut = process("amp", x, rate, treble=2.5, **settings)
            gain = np.linalg.norm(cut[rate//4:])/np.linalg.norm(flat[rate//4:])
            self.assertAlmostEqual(20*np.log10(gain), 6.3, delta=1)

    def test_amplifiers_and_speakers(self):
        for rate in RATES:
            t = np.arange(rate//4)/rate
            x = np.column_stack((.1*np.sin(2*np.pi*220*t), np.zeros_like(t)))

            def amp(**settings):
                effect = parse_effect(saved_device("Amp", AMP | settings), 120)
                return process("amp", x, rate, **effect["controls"])

            for i, db in enumerate((-40.3, -31.7, -22.2, -22.7, -33.2, -16.6, -31.5)):
                y = amp(AmpType=i)
                self.assertAlmostEqual(10*np.log10(np.mean(y[rate//10:, 0]**2)), db, delta=3)
                np.testing.assert_array_equal(y[:, 1], 0)

            # Blues changes phase as well as level above the master midpoint.
            x[:, 0] = .001*np.sin(2*np.pi*110*t)

            def fundamental(volume):
                return np.fft.rfft(amp(Volume=volume)[-rate//5:, 0])[22]

            midpoint = fundamental(5)
            self.assertAlmostEqual(20*np.log10(abs(fundamental(3)/midpoint)), -6, delta=.5)
            boosted = fundamental(6)/midpoint
            self.assertAlmostEqual(20*np.log10(abs(boosted)), 6, delta=1)
            self.assertAlmostEqual(np.angle(boosted, deg=True), -58, delta=5)

            x = np.zeros((round(.55*rate), 2))
            x[0, 0] = .7
            responses = set()
            for i in range(30):
                speaker, mic = divmod(i, 6)
                patch = dict(CAB, CabinetType=speaker, MicrophonePosition=mic//2, MicrophoneTypeSwitch=bool(mic%2))
                c = parse_effect(saved_device("Cabinet", patch), 120)["controls"]
                y = process("cabinet", x, rate, **c)
                np.testing.assert_array_equal(y[:, 1], 0)
                self.assertGreater(np.linalg.norm(y), .08)
                self.assertLess(abs(y[-512:]).max(), 1e-5)
                if c["position"] == 2:
                    # Far-mic impulse energy relative to the first 10 ms.
                    bins = y[:rate//5, 0].reshape(20, -1)
                    energy = np.sum(bins**2, axis=1)
                    np.testing.assert_allclose(10*np.log10(energy[[10, 19]]/energy[0]),
                                               [-45, -81], atol=8)
                responses.add(y[:128].tobytes())
            self.assertEqual(len(responses), 30)
            mono = process("cabinet", x, rate, **dict(c, dual=0))
            np.testing.assert_allclose(mono, y[:, :1].repeat(2, axis=1)/2, atol=1e-6)

    def test_relocated_automated_chain(self):
        tree = read(ROOT/"examples/Sine Send.als")
        track = tree.find(".//MidiTrack")
        track.find("DeviceChain/DeviceChain/Devices").clear()
        synth = insert(track, "StringStudio", string_settings(Polyphony=0, PortamentoLegato=True))
        amp = insert(track, "Amp", AMP)
        cab = insert(track, "Cabinet", CAB)
        envelope(track, synth, "StringDecay", 3000000, "FloatEvent", [(0, .4), (2, .7)])
        envelope(track, amp, "Gain", 3000001, "FloatEvent", [(0, 3), (2, 6)])
        envelope(track, cab, "MicrophonePosition", 3000002, "EnumEvent", [(0, 0), (2, 2)])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            root, song = moved_project(folder, tree)
            self.assertEqual([d["kind"] for d in song["tracks"][0]["effects"]], ["amp", "cabinet"])
            for rate in RATES:
                target = folder/"mix.wav"
                render_cli(root, target, rate, "--tail", "0", cwd=folder)
                x = sf.read(target)[0]
                for note in (x[rate//2:rate], x[3*rate//2:]):
                    self.assertGreater(abs(note).max(), .001)
