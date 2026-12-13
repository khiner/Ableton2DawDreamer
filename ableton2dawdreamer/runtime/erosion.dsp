import("stdfaust.lib");
bypass = library("effect_bypass.lib");

active = nentry("active", 1, 0, 1, 1);
clockReset = checkbox("clock_reset");
amount = hslider("amount", .2, 0, 1, .001);
frequency = hslider("frequency_hz", 500, 19.9999, 18000.1, .001);
filterWidth = hslider("filter_width", 1, .0999999, 2.5, .001);
noiseBlend = hslider("noise_blend", .5, 0, 1, .001);
stereoWidth = hslider("stereo_width", .25, 0, 1, .001);

center = min(.495 * ma.SR, frequency);
// The oscillator tunes in octaves. Quantize the octave control before
// expanding its fractional part, since even small errors accumulate as phase.
tuned = pow(2,floor(octaves)) * (1+t*(.6930501+t*(.24128753+t*(.05217436+t*.013488))))
with {
    octaves = rint(65536*ma.log2(frequency))/65536;
    t = ma.frac(octaves);
};
sine = sin(2 * ma.PI * phase)
with {
    increment = tuned / ma.SR;
    advance(previous) = ma.frac(previous + increment') * (1 - restart);
    phase = advance ~ _;
    restart = (ba.time == 0) | (clockReset != clockReset') | turnedOn;
};
span = pow(2, .5 * filterWidth);
quality = 1 / (span - 1/span);

// Odd increments give the two noise generators their full period.
stream = int(nentry("stream",0,0,8388607,1));
bandNoise(seed) = no.noise_env(seed).noise : fi.svf.bp(center, quality)
                  : *(sqrt((5.0/6) * ma.SR / center) / quality);
noiseLeft = bandNoise(4*stream+12345);
noiseRight = bandNoise(4*stream+67891);
base = .002 * ma.SR;
capacity = 4096;
latency = int(base);
turnedOn = active > active';
// The wet read head starts with input written since the last enable event.
inputStart = ba.sAndH(turnedOn, ba.time);
wetMix = bypass.wetMix(active, latency);

head(tone, random) = min(2 * base, max(1, base + .00016 * ma.SR * amount
                                      * it.interpolate_linear(noiseBlend, tone, random)));
read(delay, x) = it.interpolate_cubic(ma.frac(delay), at(-1), at(0), at(1), at(2))
with {
    at(offset) = de.delay(capacity, age, x) * (ba.time - age >= inputStart)
    with {
        age = int(delay) + offset;
    };
};
channel(tone, random, input) = it.interpolate_linear(wetMix, dry, wet)
with {
    dry = de.delay(capacity, latency, input);
    wet = read(head(tone, random), input);
};

stereo(l, r) = channel(sine, noiseLeft, l),
               channel((1 - 2*stereoWidth) * sine, it.interpolate_linear(stereoWidth, noiseLeft, noiseRight), r);

process = stereo;
