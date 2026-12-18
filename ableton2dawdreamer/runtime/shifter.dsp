import("stdfaust.lib");
fine = hslider("fine",0,-500,500,.00001);
hz = fine+hslider("shift_hz",0,-10500,10500,.00001);
driveOn = checkbox("drive_on");
driveDb = hslider("drive_db",0,0,24,.00001);
wet = hslider("wet",1,0,1,.00001);
// Two cascades of second-order allpasses approximate a quadrature pair.
// Each branch's phase response was fitted to the 48 kHz stereo impulse probe.
ap(a) = fi.allpass_comb(2,2,-a);
inphase = ap(.077144) : ap(.482011) : ap(.796808) : ap(.941253);
quadrature = ap(.265978) : ap(.665131) : ap(.884097) : ap(.982006) : mem;
mode = nentry("mode",1,0,2,1);
fineR = -2*fine*checkbox("wide")+hslider("right_offset",0,-1000,1000,.00001);
pitch = fine+hslider("pitch",0,-25,25,.00001);
window = hslider("window",.08,.00999999,.35,.000001);
amount = hslider("lfo_amount",0,0,5000,.00001);
rate = hslider("lfo_rate",1,.00001,400,.00001);
offset = hslider("lfo_offset",0,0,360,.00001);
spread = hslider("phase_offset",0,0,360,.00001);
wave = nentry("waveform",0,0,9,1);
width = hslider("width",.01,0,1,.00001);
synced = checkbox("lfo_synced");
env = hslider("env_amount",0,-5000,5000,.00001);
attack = hslider("attack",.001,.00009999,.03,.0000001);
release = hslider("release",.01,.00009999,.400001,.0000001);
delaySec = hslider("delay_seconds",0,0,4,.000001);
fb = hslider("feedback",0,0,.99999,.00001);
tone = hslider("feedback_tone",22000,300,22000,1);

phase(f) = ((+(f) : fmod(_,ma.SR)) ~ _)*2*ma.PI/ma.SR;
ringDrive(x,carrier) = driven / pow(1+pow(abs(driven)/.849,4.93),1/4.93)
with {
    signal = ba.db2linear(driveDb)*x;
    power = signal*signal;
    driven = signal*carrier/sqrt(1+.484*power+.0204*power*power);
};
duty = hslider("duty",0,-1,1,.00001);
bend(p,power) = p + abs(duty)*(curve-p)
with { curve = ba.if(duty>=0,1-pow(1-p,power),pow(p,power)); };
lfoOffset(ch) = (offset+ch*spread)/360;
lfoDelay(dutyScale) = de.delay(512,int(ma.SR*(1.0/750 + abs(duty)/dutyScale)+.5));
lfo(ch) = ba.selectn(10,wave,sine,triangle,analog,steps,rounded,
                      saw,-saw,square,randomRamp,sampleHold)
with {
    clock = phase(rate)/(2*ma.PI);
    shifted = clock+lfoOffset(ch);
    p = ma.frac(shifted);
    bent = bend(p,8.048);
    sine = sin(2*ma.PI*bent);
    triangle = 1-4*abs(ma.frac(bent+.25)-.5);
    analog = max(-1,min(1,(.066+.152*(1-4*abs(bent-.5)))/max(.25,rate)));
    steps = round(2*triangle)*.5;
    rounded = round(4*triangle)*.25;
    saw = 2*ma.frac(bent+.5)-1;
    square = 2*(bent<.5)-1;
    wrap = clock<clock';
    cycle = (+(int(wrap)) ~ _);
    shiftedCycle = cycle + int(shifted);
    noise(seed) = 2*ma.frac(sin(12.9898*(seed+1))*43758.5453)-1;
    first = noise(shiftedCycle);
    next = noise(shiftedCycle+1);
    randomRamp = first + p*(next-first);
    sampleHold = noise(4*cycle+int(4*shifted))*(1-2*ch*width);
};
envelope(x) = 1.5085*env*an.amp_follower_ar(attack,release,x);
shift(f,active,x) = ba.db2linear(-.001*f)*ba.if(f<0,down,up)
with {
    angle = phase(abs(f)*active);
    c = cos(angle);
    s = sin(angle);
    up = inphase(x)*c - quadrature(x)*s;
    down = inphase(x*c) + quadrature(x*s);
};
// Two read heads move through the same window half a cycle apart.
transpose(st,x) = tap(d)+tap(fmod(d+length/2,length))
with {
    length = 2*int(window*ma.SR/2+.5);
    // Interpolate the modulated sine pitch ratio on a 144-step octave grid.
    fine = st*12;
    ratio = pow(2,floor(fine)/144)*(1+ma.frac(fine)*(pow(2,1.0/144)-1));
    advance = 1-ba.if((amount>0)*(wave==0)*(1-synced),ratio,pow(2,st/12));
    wrap(v) = ba.if(v<0,v+1,ba.if(v>=1,v-1,v));
    d = length*(((+(advance/length) : wrap) ~ _)');
    tap(lag) = (4*(lag/length)*(1-lag/length))*de.fdelay(131072,lag,x);
};
effect(ch,pitchEnv,ringActive,frequencyActive,midiPitch,midiHz,x) =
    select3(mode,pitched,shift(f,frequencyActive,x),ring)
with {
    // Delay the LFO signal by the measured control latency, including duty shaping.
    lfoSignal = lfo(ch);
    modulation = amount*(lfoSignal : lfoDelay(800)) + envelope(x);
    f = hz + midiHz + fineR*ch + modulation;
    pitchTick = (ba.time%32)==0;
    // Fixed-point phase keeps slow modulation accurate over successive pitch windows.
    period = 1073741824;
    step = rate*period/ma.SR;
    subsample = (+(ma.frac(step)) : ma.frac) ~ _;
    tick = int(step) + (subsample < subsample');
    pitchClock = ((+(tick) : &(period-1)) ~ _)/float(period);
    p = ma.frac(pitchClock + lfoOffset(ch));
    bent = bend(p,8)*(1-.004*abs(duty));
    sine = sin(2*ma.PI*bent) : si.smooth(ba.tau2pole(.001058)) : ba.sAndH(pitchTick);
    freeSignal = ba.if(wave==0,sine,lfoSignal : lfoDelay(1000));
    pitchLfo = ba.if(synced,lfoSignal,freeSignal);
    pitched = transpose(pitch + midiPitch + amount*pitchLfo + pitchEnv,x);
    // Live starts the carrier at the first input, with a fractional-frame offset.
    carrier = cos(phase(f*ringActive)' - .35*2*ma.PI*f/ma.SR);
    ring = ba.if(driveOn,ringDrive(x,carrier),x*carrier);
};
feedbackTone(x) = ba.if(tone>=22000,x,fi.lowpass(1,min(tone,.49*ma.SR),x));
stereo(midiMode,left,right,midiPitch,midiHz) = channel(0,left),channel(1,right)
with {
    pitchEnv = env*an.amp_follower_ar(attack,release,left+right);
    ringActive = (max(abs(left),abs(right))>1e-8) : (max ~ _);
    frequencyActive = ba.if(midiMode,ringActive,1);
    dryGain = ba.if(mode==2,1-wet,cos(wet*ma.PI/2));
    wetGain = ba.if(mode==2,wet,sin(wet*ma.PI/2));
    wetPath(ch) = de.delay(1,delaySec>0) : (+ : feedbackTone : de.fdelay(1048576,delaySec*ma.SR)
        : effect(ch,pitchEnv,ringActive,frequencyActive,midiPitch,midiHz)) ~ *(fb);
    channel(ch,x) = dryGain*x + wetGain*wetPath(ch,x);
};

process(left,right) = stereo(0,left,right,0,0);
