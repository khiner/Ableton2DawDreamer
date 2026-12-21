import("stdfaust.lib");

active = nentry("active", 1, 0, 1, 1);
filterOn = checkbox("filter_on");
filterMode = nentry("filter_mode", 2, 0, 3, 1);
filterHz = hslider("filter_hz", 500, 50, 8000, .01);
mode = checkbox("mode");
constant = checkbox("constant");
decay = hslider("decay", 50, 0, 100, .01);
color = hslider("color", 90, 0, 100, .01);
width = hslider("width", 1, 0, 1, .001);
wet = hslider("wet", .5, 0, 1, .001);
outputGain = hslider("gain_db", 0, -15, 15, .01) : ba.db2linear;
note = hslider("note", 48, 12, 84, .001);
enabled(i) = checkbox("on%i");
gain(i) = hslider("gain%i", 1, 0, 2, .0001);
fine(i) = hslider("tune%i", 0, -50, 50, .01) * .01;
relative(i) = hslider("pitch%i", 0, -24, 24, .001);
noteDegree = hslider("note_degree", 0, -21, 21, .001);
relativeDegree(i) = hslider("pitch_degree%i", 0, -21, 21, .001);
useScale = checkbox("use_scale");
scaleRoot = nentry("scale_root", 0, 0, 11, 1);
scaleMask = nentry("scale_mask", 0, 0, 4095, 1);

tunedPitch(index) = index;

scaleHas(p) = (int(scaleMask) >> p) & 1;
scaleSize = max(1, sum(p, 12, scaleHas(p)));
scaleStep(degree) = octave * 12 + sum(p, 12, scaleHas(p) * p * (rank(p) == position))
with {
    octave = int(floor(float(degree) / float(scaleSize)));
    position = degree - octave * scaleSize;
    rank(p) = sum(j, 12, scaleHas(j) * (j < p));
};
scaledPitch(degree) = 48 + scaleRoot + a + (b - a) * (degree - floor(degree))
with {
    step = int(floor(degree));
    a = scaleStep(step);
    b = scaleStep(step + 1);
};
// The first resonator tunes the whole bank, even when its output is muted.
pitch(1) = bankPitch(0,0,0);
pitch(i) = bankPitch(relative(i),relativeDegree(i),fine(i));
bankPitch(semitones,degrees,detune) = fine(1) + detune +
    select2(useScale & (scaleMask > 0), tunedPitch(note + semitones), scaledPitch(noteDegree + degrees));

readHeadSlew(x) = tick ~ _
with {
    retention = exp(-1.0 / 192);
    tick(previous) = select2(ba.time > 0, x, x + retention * (previous - x));
};

excite(x) = select2(filterOn, x, filtered)
with {
    low = x : fi.svf.lp(filterHz, .707);
    high = x : fi.svf.hp(filterHz, .707);
    band = x : fi.svf.bp(filterHz, .6661) : /(.6661);
    notch = x : fi.svf.notch(filterHz, .6661);
    filtered = ba.selectn(4, int(filterMode), low, high, band, notch);
};

// Logarithmic pole and phase-delay measurements over the Color travel.
colorCurve(data) = it.interpolator_cubic(knot, it.make_idv(.08 * color))
with {
    knot(i) = data, int(min(8, max(0, i))) : rdtable;
};

rateBlend = min(1, max(0, (ma.SR - 44100) / 3900));
colorTable(lowRate, highRate) = it.interpolate_linear(rateBlend, colorCurve(lowRate), colorCurve(highRate));
readOffset = colorTable(
    waveform {2.57072, 2.28717, 1.99195, 1.68346, 1.35587, 1.00269, .59468, .04319, -1.08542},
    waveform {2.65608, 2.37300, 2.07769, 1.77051, 1.45141, 1.10520, .71709, .21981, -.62632});
readKey = colorTable(
    waveform {.0458, .0405, .0353, .0301, .0254, .0210, .0171, .0132, .0044},
    waveform {.0457, .0402, .0351, .0299, .0252, .0204, .0163, .0116, .0030});
poleDelay = colorTable(
    waveform {2.54229, 2.23232, 1.91768, 1.59748, 1.26384, .90553, .49303, -.05802, -1.19539},
    waveform {2.62759, 2.31849, 2.00534, 1.68679, 1.35707, 1.00755, .61452, .11718, -.73480});
poleKey = colorTable(
    waveform {.0436, .0389, .0340, .0292, .0247, .0205, .0167, .0130, .0040},
    waveform {.0435, .0387, .0338, .0289, .0243, .0198, .0156, .0113, .0026});

lowpassTime(samples) = fi.tf1(gain, gain, 2*gain - 1)
with {
    gain = 1 / (1 + 2*samples);
};

// Each repeat returns through the same two damping poles as the first tap.
ring(i, x) = x : ((+ : de.fdelay(16384, tap) : lowpassTime(damping) : lowpassTime(.113*damping)) ~ *(feedback))
with {
    // Both the read head and its damping use the delay line's playable range.
    key = min(109, max(ba.hz2midikey(ma.SR / 16384), pitch(i)));
    period = min(16384, ma.SR / ba.midikey2hz(key));
    hz = ma.SR / period;
    damping = exp(poleDelay + poleKey * (54-key));
    tap = readHeadSlew(max(1, period - exp(readOffset + readKey * (54-key))));
    d = decay / 100;
    t60 = select2(constant, 2.77 * sqrt(233.0819 / hz), 3.6) * d*d *(1 + 1.17*exp(-d/.093));
    feedback = exp(log(.001) * period / (ma.SR * max(1e-6, t60))) * select2(mode, -1, 1);
};

voice(i, input) = ring(i, input * enabled(i)) * gain(i);
stereo(left, right) = left + amount * (output(wideL) - left), right + amount * (output(wideR) - right)
with {
    l = excite(left);
    r = excite(right);
    first = voice(1, (l + r) * .5);
    wideL = voice(2, l) + voice(4, l);
    wideR = voice(3, r) + voice(5, r);
    mid = (wideL + wideR) * .5;
    output(wide) = (first + mid + width * (wide - mid)) : fi.highpass(1, 297) : *(.25 * outputGain);
    amount = .5 * (1 - cos(ma.PI * wet)) * active;
};

process = stereo;
