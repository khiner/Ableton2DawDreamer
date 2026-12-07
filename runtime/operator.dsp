import("stdfaust.lib");
o = library("operator_oscillators.lib");
freq = hslider("freq", 440, 1, 20000, 0.01);
gain = hslider("gain", 1, 0, 1, 0.001);
gate = button("gate");
attack = hslider("attack", 0.01, 0, 60, 0.00001);
decay = hslider("decay", 0.1, 0, 60, 0.00001);
sustain = hslider("sustain", 1, 0, 1, 0.00001);
release = hslider("release", 0.05, 0, 60, 0.00001);
velocity = hslider("sensitivity", 0, 0, 1, 0.001);
level = nentry("level",1,0,64,0.00001);
// The saved neutral attack slope is linear. The Live 50 ms release
// reaches -60 dB in about 34 ms in the isolated Operator capture.
operatorVoice(freq,gain,gate) = voice, gate | (env > 0.000001)
with {
    age = (+(1) * gate) ~ _;
    // Saved exponential slopes traverse a level-dependent range in the saved time.
    velGain = pow(1 + velocity * (2*gain - 1), 2);
    slope(range) = o.expSlope(16384*range*velGain);
    keyDown = select2(age < attack*ma.SR,
        sustain+(1-sustain)*exp(-slope(1-sustain)*max(0,age-attack*ma.SR)/max(1,decay*ma.SR)),
        min(1,age/max(1,attack*ma.SR)));
    releaseStart = ba.sAndH(gate < gate',keyDown');
    releaseAge = o.elapsed(1,gate);
    released = releaseStart*exp(-slope(releaseStart)*releaseAge/max(1,release*ma.SR));
    cutTime = max(0,log(max(1,releaseStart/0.001))*release*ma.SR/slope(releaseStart));
    tail = o.zeroReleaseTail(releaseStart,releaseAge,cutTime,released);
    env = select2(gate,tail,keyDown);
    voice = level * sin(2*ma.PI*os.hsp_phasor(1,freq,gate > gate',freq/ma.SR)) * env
            * velGain;
};
// Keep the allocator from reclaiming a quiet release at a sine zero-crossing.
process = operatorVoice(freq,gain,gate);
effect = _,! <: _,_;
