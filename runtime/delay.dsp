import("stdfaust.lib");
stepTime(time, position) = time : ba.sAndH((position == 0) | ((ba.time % 16) == int(position)));
seconds = stepTime(hslider("seconds",0.25,0.001,5,0.000001),
                   nentry("seconds_step_frame",0,0,15,1));
right = stepTime(hslider("seconds_right",0,0,5,0.000001),
                 nentry("seconds_right_step_frame",0,0,15,1));
ping = checkbox("ping_pong");
fb = hslider("feedback",0.3,0,0.95,0.000001);
wet = hslider("wet",0.5,0,1,0.000001);
filterOn = checkbox("filter_on");
center = hslider("filter_hz",1000,20,20000,0.001);
width = hslider("filter_width",2,0.5,9,0.001);
freeze = checkbox("freeze");
initialFreeze = freeze : ba.sAndH(ba.time == 0);
freezeMix = rampFreeze ~ _
with {
    rampFreeze(previous) = select2(ba.time == 0,
        max(0,min(1,previous + (2*freeze-1)/(.025*ma.SR))), initialFreeze);
};
timeAmount = hslider("time_amount",0,0,1,.000001);
filterAmount = hslider("filter_amount",0,0,1,.000001);
lfoRate = hslider("modulation_rate",.5,.001,200,.000001);
waveShape = nentry("waveform",0,0,6,1);
morph = hslider("morph",0,0,1,.000001);

// Calculating phase from integer frames avoids cumulative rounding across long Arrangements.
phaseAt(frame) = ma.frac(ma.frac(wholeSeconds*lfoRate) + frameInSecond*lfoRate/ma.SR)
with {
    frameInSecond = frame % int(ma.SR);
    wholeSeconds = (frame-frameInSecond) / int(ma.SR);
};
phase = phaseAt(ba.time);
wrapped = phase < phase';
randomStep = no.noise : ba.sAndH(wrapped | (ba.time == 0));
wander = randomStep : si.smooth(ba.tau2pole(.25/lfoRate));
// Morph skews the progression through a deterministic waveform. The
// coefficients describe a continuous, endpoint-preserving phase curve.
morphCoefficient(a,b,c,d,e) = a*segment(0,.25) + (b-a)*segment(.25,.42)
    + (c-b)*segment(.42,.5) + (d-c)*segment(.5,.83) + (e-d)*segment(.83,1)
with {
    segment(lo,hi) = max(0,min(1,(morph-lo)/(hi-lo)));
};
waveAt(phase) = ba.selectn(7,waveShape,sin(2*ma.PI*p),1-4*abs(ma.frac(p+.25)-.5),
    p,1-p,2*(p<.5)-1,randomStep,wander)
with {
    a = morphCoefficient(-1.006556,-1.360761,-1.48913,-1.926653,-2.072898);
    b = morphCoefficient(0.730185,-0.217156,-0.753389,-1.921541,-3.894308);
    c = morphCoefficient(2.501466,5.453201,6.156745,-6.560894,1.514308);
    d = morphCoefficient(-5.940394,-8.441412,-7.323767,36.499835,-30.372484);
    e = morphCoefficient(4.69105,4.807388,2.261791,-47.923836,37.768129);
    f = morphCoefficient(-1.224879,-0.731354,0.525785,20.363375,-5.130021);
    curve = a+phase*(b+phase*(c+phase*(d+phase*(e+phase*f))));
    skew = phase/(phase+(1-phase)*exp(curve));
    p = select2(morph>0,phase,skew);
};
wave = waveAt(phase);
movingCenter = center*pow(2,2*filterAmount*wave);
band = fi.highpass(2,min(.49*ma.SR,max(50,movingCenter*pow(2,-width/2))))
     : fi.lowpass(2,min(min(.49*ma.SR,18000),movingCenter*pow(2,width/2)));
transition = nentry("transition",0,0,2,1);
maximum = 262144;

// The read head traverses a fixed interval of a clock whose speed the LFO
// changes. Split the accumulated correction to retain sub-frame precision.
timeDepth = timeAmount*timeAmount*timeAmount;
delayLimit = min(maximum-3,ma.SR*5-1);
boundedDelay(d) = max(0,min(delayLimit,d));
warpedDelay(base, timeWave) = follow ~ _
with {
    warpCorrection = pow(2,timeDepth*timeWave)-1;
    clockFraction = (+(warpCorrection) : ma.frac) ~ _;
    carry = int(floor(clockFraction' + warpCorrection));
    clockHalf = 524288;
    clockMask = 2*clockHalf-1;
    clockFrames = (+(carry) : &(clockMask)) ~ _;
    clockDelta(frames) = (clockFrames - de.delay(maximum,frames,clockFrames) + clockHalf : &(clockMask))
                        - clockHalf + clockFraction - de.delay(maximum,frames,clockFraction);
    follow(previous) = refine(boundedDelay(previous + base - base'));
    refine(d) = boundedDelay(d - (d + correction - base)/slope)
    with {
        frames = int(d);
        mix = d - frames;
        low = clockDelta(frames);
        high = clockDelta(frames+1);
        correction = low + (high-low)*mix;
        slope = max(.5,1+high-low);
    };
};

transitionDelay(origin, time, input) = ba.selectn(3, transition, repitch, fade, jump) with {
    frames = ma.SR*time-1;
    age = max(0,ba.time-origin);
    timeWave = waveAt(phaseAt(age));
    jumpRatio = pow(2,timeDepth*(2*(timeWave>=0)-1));
    modulatedDelay(base) = select2(transition==2,warpedDelay(base,timeWave),base*jumpRatio);
    tap(t) = de.fdelay3(maximum,boundedDelay(t),input);
    read(t) = tap(t + modulation)
    with {
        // A saved Freeze starts with a nominal tap and no clock correction.
        modulation = (modulatedDelay(t+1) - (t+1)) : ba.sAndH(1-freeze);
    };
    changed = (frames != frames') * (ba.time > 0);
    changes = changed : (+ ~ _);
    previous = frames' : ba.sAndH(changed);
    elapsed = (ba.time - (ba.time : ba.sAndH(changed))) / ma.SR;
    // Measured read-head acceleration depends on the step's direction and
    // size. The tail slows as it closes the remaining distance.
    shortening = previous > frames;
    distance = abs(previous-frames)/ma.SR;
    small = max(0,min(1,(distance-.05)/.07));
    large = max(0,min(1,(distance-.12)/.11));
    bySize(a,b,c) = a+(b-a)*small+(c-b)*large;
    rampTime = select2(shortening,bySize(.19275,.18613,.21594),bySize(.18245,.17683,.18042));
    t = min(elapsed,rampTime);
    shorter = (bySize(21.7,20.467,16.108)+t*(bySize(-14.30,-.887,19.50)
        +t*(bySize(-163.53,-84.95,14.33)+t*bySize(444.56,110.02,-218.15))))*t*t;
    rate = bySize(8.007,15.280,54.561);
    longer = bySize(8.050,5.423,2.642)*(t-log(1+rate*t)/rate)
        +t*t*(bySize(-1.268,-.091,4.320)+t*bySize(-1.964,-1.859,-9.682));
    accelerated = max(0,1-select2(shortening,longer,shorter));
    decay = exp(0-9.72*max(0,elapsed-rampTime));
    shape = select2(shortening,bySize(-.272,-.493,-.843),bySize(.261,.693,1.489));
    remaining = accelerated*decay / (1+shape*accelerated*(1-decay));
    repitch = select2(changes > 1,jump,read(frames+(previous-frames)*remaining));
    // The first time change starts the same clock used by the Fade LFO.
    // Later changes are sampled at the next crossfade boundary.
    period = max(1,int(.025*ma.SR)-1);
    firstChange = (changes == 1) & changed;
    fadeOrigin = ba.time : ba.sAndH(firstChange);
    fadeOffset = (ba.time-fadeOrigin) % period;
    fadeTick = (ba.time == 0) | ((changes > 0) & (fadeOffset == 0));
    target = frames : ba.sAndH(fadeTick);
    prior = target' : ba.sAndH(fadeTick);
    crossfade = tap(prior) + (tap(target)-tap(prior))*fadeOffset/float(period);
    staticFade = select2((changes > 0) & (ba.time-fadeOrigin >= period),tap(frames),crossfade);

    // The modulation clock requests a new tap after each 25 ms crossfade.
    offset = age % period;
    boundary = age-offset;
    fadeTap(at) = tap(frames + held)
    with {
        correction = (frames+1)*(pow(2,timeDepth*waveAt(phaseAt(max(0,at))))-1);
        held = correction : ba.sAndH(1-freeze);
    };
    old = fadeTap(boundary-period);
    fadeProgress = offset/float(period) : ba.sAndH(1-freeze);
    motion = old + fadeProgress*(fadeTap(boundary)-old);
    fade = select2(timeAmount>0,staticFade,motion);
    jump = read(frames);
};
line(origin,time,filtered) = + : (_ <: _,band : freezeFilter) : transitionDelay(origin,time)
with {
    freezeFilter(dry,wet) = select2(filtered,dry,wet + freezeMix*(dry-wet));
};
feedback(l,r) = loopGain*select2(ping,l,r), select2(ping,loopGain*r,l)
with { loopGain = fb + freezeMix*(1-fb); };
merge(a,b,c,d) = a,c,b,d;
echo(origin) = (merge : (line(origin,seconds,filterOn),
                        line(origin,select2(right>0,seconds,right),filterOn*(1-ping)))) ~ feedback : (mem,mem);
powerMix = checkbox("equal_power");
dryGain = select2(powerMix,1-wet,cos(wet*ma.PI/2))*(wet<1);
wetGain = select2(powerMix,wet,sin(wet*ma.PI/2));
echoInput(firstSignal,hasSignal,l,r) = inputGain*select2(ping,l,(l+r)/sqrt(2)), inputGain*select2(ping,r,0) with {
    // A saved Freeze begins its input fade when the processor receives audio.
    elapsed = (ba.time-firstSignal)/ma.SR;
    thawed = (1-freeze) : (max ~ _);
    savedFade = hasSignal*min(1,max(0,elapsed/.025));
    inputGain = 1 - select2(initialFreeze*(1-thawed), freezeMix, savedFade);
};
mix(l,r,leftEcho,rightEcho) = dryGain*l + wetGain*leftEcho, dryGain*r + wetGain*rightEcho;
process(l,r) = (l,r,(echoInput(firstSignal,hasSignal,l,r) : echo(firstSignal))) : mix
with {
    hasSignal = (max(abs(l),abs(r)) > 1e-10) : (max ~ _);
    firstSignal = ba.time : ba.sAndH(hasSignal > hasSignal');
};
