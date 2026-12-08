import("stdfaust.lib");
import("sample_common.lib");
fx = environment {
    // Independent playback-effect models for the Drum Sampler read head.

    stretch = 1;
    loop = 2;
    pitchEnv = 3;
    punch = 4;
    eightBit = 5;
    fm = 6;
    ringMod = 7;
    subOsc = 8;
    noiseOsc = 9;

    mode = nentry("drumEffect",0,0,9,1);
    baseAmount = nentry("drumEffectAmount",0,-1,30001,0.00001);
    baseParameter = nentry("drumEffectParameter",0.1,0,24000,0.00001);
    enabled(which) = mode == which;
    depth(target) = drumModAmount*(drumModTarget==target);
    velocityUnit(v) = max(0,(127*v-1)/126);
    bipolar(v) = 2*velocityUnit(v)-1;
    amount(v) = ba.selectn(10,int(mode))(
        baseAmount, max(1,baseAmount*pow(2,4*first*bipolar(v))),
        min(1,max(0,baseAmount+first*velocityUnit(v))),
        max(-1,min(1,baseAmount+first*velocityUnit(v))),
        baseAmount*attenuation, baseAmount*pow(2,2*first*bipolar(v)),
        baseAmount*attenuation, baseAmount*attenuation^2, baseAmount*attenuation,
        baseAmount*attenuation)
    with {
        first = depth(4);
        velocity = velocityUnit(v);
        attenuation = 1 - select2(first<0,first*(1-velocity),0-first*velocity);
    };
    parameter(v) = baseParameter*pow(2,depth(5)*bipolar(v)*octaves)
    with {
        octaves = ba.selectn(10,int(mode))(0,8,4,4,8,4,14,14,2,10);
    };
    elapsed(age) = age/ma.SR;
    effectPhase(hz, age) = 2*ma.PI*ma.frac(hz*elapsed(age));
    modEnvelope(age, decay) = exp(-6.9*elapsed(age)/max(1/ma.SR,decay));
    instantSpeed(speed, age, ratio, decay, amount, parameter) = speed*pow(2,offset) + fmDelta
    with {
        offset = enabled(pitchEnv)*amount*4*
                 exp(0-log(1024)*elapsed(age+0.5)/max(1/ma.SR,parameter));
        // The FM oscillator is a bipolar parabola. Its excursion is additive in
        // source frames, and can briefly reverse the sample head.
        phase = ma.frac(parameter*ratio*elapsed(age));
        half = ma.frac(2*phase);
        wave = (1-2*(phase>=.5))*4*half*(1-half);
        // The modulation drops to about 1% after Decay plus 50 ms.
        fmDelta = enabled(fm)*10*amount*wave*exp(-4.6085*elapsed(age)/(decay+0.05));
    };
    loopBeginning(length,amount) = min(length-1,max(0,amount*length));
    loopSize(length,start,sourceRate,parameter) = max(1,min(length-start,parameter*sourceRate));
    renderLength(length,amount) = select2(enabled(stretch),length,length*max(0.125,amount));
    eightBitPeriod(ratio,amount) = ma.SR/max(1,amount*ratio);
    eightBitClock(age,ratio,amount) = advance ~ _ with {
        period = max(1,eightBitPeriod(ratio,amount));
        advance(previous) = ba.if(age==0,0,previous-1+period*(previous<=0));
    };

    shape(x, age, ratio, decay, clock, amount, parameter) = driven*ringGain*punchGain + sub + noise
    with {
        ringPhase = effectPhase(parameter*ratio,age);
        ringDepth = amount*0.623*exp(-4.62*elapsed(age)/max(1/ma.SR,decay));
        ringGain = 1+enabled(ringMod)*ringDepth*(pow(cos(ringPhase),4)-0.874);
        punchPhase = elapsed(age)-0.032;
        punchWidth = select2(punchPhase<0,max(0.001,0.92*parameter),0.0265);
        punchDepth = exp(0-(punchPhase/punchWidth)^2);
        punchGain = 1+enabled(punch)*amount*(0.735-1.48*punchDepth);
        sub = enabled(subOsc)*0.10*pow(amount,3)*modEnvelope(age,decay)*
              sin(effectPhase(parameter*ratio,age)+0.12);
        noiseCutoff = max(20,min(0.47*ma.SR,parameter*ratio));
        noiseColorCutoff = ma.SR/ma.PI*atan(ma.PI*8000/ma.SR);
        noiseDecay = (6.35+4.95*ratio)/max(1/ma.SR,decay);
        noise = enabled(noiseOsc)*2.33*pow(amount,3)*exp(-noiseDecay*elapsed(age))*
                (no.noise : fi.svf.bp(noiseCutoff,1.26) : fi.svf.lp(noiseColorCutoff,0.7071));
        // Logarithmic amplitude codes precede the decaying two-pole low-pass.
        logStep = 0.042765;
        // At and above the output rate, Live acquires the preceding output
        // frame on every tick. Below that limit the hold uses a fractional tap.
        fullRate = eightBitPeriod(ratio,amount)<=1;
        sampled = select2(fullRate,x+(x'-x)*max(0,-clock),x');
        quantized = ma.signum(sampled)*exp(logStep*floor(log(max(1e-12,abs(sampled)))/logStep));
        held = ba.sAndH(fullRate|(clock<=0),quantized);
        cutoff = min(.475*ma.SR,300 + (20000-300)*exp(-6.907755*elapsed(age)/max(1/ma.SR,parameter)));
        filtered = held : fi.svf.lp(cutoff,.458);
        driven = select2(enabled(eightBit),x,filtered);
    };
};
attack = nentry("attack",0,0,60,0.00001);
hold = nentry("hold",1,0,120,0.00001);
decay = nentry("decay",1,0,120,0.00001);
drum = checkbox("drum");
drumGate = checkbox("drumGate");
drumPan = nentry("drumPan",0,-1,1,0.0001);
pitchEnvelope = checkbox("pitchEnvelope");
pitchRatio(f) = f/rootHz*ma.SR/sourceRate;
sourceRate = nentry("sourceRate",48000,1,1000000,1);
filterMode = nentry("filterMode",0,0,4,1);
filterHz = min(0.49*ma.SR,baseFilterHz);
filterGain = nentry("filterGain",1,0.001,100,0.001);
filterQ = (2.0/3)*pow(1.5,5*filterRes);
filterSample(cutoff,x) = ba.selectn(5,int(filterMode))
    (x, lowpass, fi.resonlp(cutoff,2.0/3,1,lowpass),
     x : fi.svf.hp(cutoff,filterQ) : fi.svf.hp(cutoff,2.0/3),
     x : fi.peak_eq(20*log(filterGain)/log(10),cutoff,cutoff))
with { lowpass = fi.resonlp(cutoff,filterQ,1,x); };
drumModAmount = nentry("drumModAmount",0,-1,1,0.00001);
drumModTarget = nentry("drumModTarget",0,0,5,1);
modulate(target, velocity) = (drumModTarget==target)*drumModAmount*(2*velocity-1);
timeScale(target,velocity) = pow(2,4*modulate(target,velocity));
attackTime(v) = attack*timeScale(1,v);
holdTime(v) = hold*timeScale(2,v);
decayTime(v) = decay*timeScale(3,v);
edgeFrames = nentry("edgeFrames",480,1,100000,0.001);
fadeIn = nentry("fadeIn",0,0,60,0.000001);
fadeOut = nentry("fadeOut",0,0,60,0.000001);
// Polyphonic MIDI voices emit note-on impulses. The shared effect owns one
// playback head, and fades a sounding hit over the measured 1 ms before replacement.
process = trigger*freq, trigger*gain
with { trigger = (gate > gate')*((sliceCount==0)|validSlice(sliceKey(freq))); };
effect(hz,vel) = readHead(hz,vel,0);
readHead(hz,vel,noteFrames) = audio : channel,channel : panSample(select2(drum,simplerPan(hitHz),drumPan),0)
with {
    incoming = hz > 0;
    fadeTime = int(0.001*ma.SR + 0.5);
    sampleTime = fx.renderLength(sampleLength(part(hz)),fx.amount(vel))/max(1e-9,playSpeed(hz));
    triggerEnvelope = (attackTime(vel)+holdTime(vel)+decayTime(vel))*ma.SR/envelopeRate(hz);
    gateEnvelope = noteFrames+decayTime(vel)*ma.SR;
    sampleLimit = select2(fx.enabled(fx.loop),sampleTime,1e15);
    envelopeLimit = select2(drum,1e15,select2(drumGate,triggerEnvelope,gateEnvelope));
    remaining = (advance ~ _) with {
        advance(prev) = select2(incoming,max(0,prev-1),
            min(sampleLimit+(prev>1)*fadeTime,envelopeLimit+(prev>1)*fadeTime*(1-drumGate)));
    };
    overlap = incoming*(remaining' > 1);
    elapsed = framesSince(overlap);
    fading = (elapsed < fadeTime)*(max(overlap) ~ _);
    fadeGain = select2(fading,1,(fadeTime-elapsed)/(fadeTime+1));
    hit(p) = p*(1-overlap) + de.delay(256,fadeTime,p*overlap);
    trigger = hit(hz) > 0;
    hitHz = ba.sAndH(trigger,hit(hz));
    speed = playSpeed(hitHz);
    playSpeed(f) = playbackSpeed(f,(sliceCount>0)&(warpSpeed<=0));
    part(f) = select2(sliceCount>0,0,clampSlice(sliceKey(f)));
    index = part(hitHz);
    hitGain = ba.sAndH(trigger,hit(vel));
    amount = fx.amount(hitGain);
    parameter = fx.parameter(hitGain);
    heldFrames = ba.sAndH(trigger,hit(max(1,noteFrames-overlap*fadeTime)));
    age = framesSince(trigger);
    active = (max(trigger)) ~ _;
    length = sampleLength(index);
    speedNow = fx.instantSpeed(speed,age,pitchRatio(hitHz),decay,amount,parameter);
    nominal = age*speed;
    rawPos = playbackPosition(trigger,nominal,speedNow,fx.enabled(fx.pitchEnv)|fx.enabled(fx.fm));
    loopStart = fx.loopBeginning(length,amount);
    loopFrames = fx.loopSize(length,loopStart,sourceRate,parameter);
    safeSpeed = max(1e-9,speed);
    loopFirst = ceil((loopStart+loopFrames)/safeSpeed-0.01);
    loopPeriod = max(1,ceil(loopFrames/safeSpeed-0.01));
    sinceFirstWrap = max(0,age-loopFirst);
    wrappedFrames = (sinceFirstWrap - floor(sinceFirstWrap/loopPeriod)*loopPeriod)*speed;
    looping = fx.enabled(fx.loop)*(age>=loopFirst);
    loopPos = select2(looping,rawPos,loopStart+wrappedFrames);
    loopFade = min(0.009*ma.SR,loopFrames);
    loopBlend = looping*max(0,1-wrappedFrames/max(1,loopFade));
    loopOther = select2(sinceFirstWrap<loopPeriod,loopStart+loopPeriod*speed,loopFirst*speed)+wrappedFrames;
    // Stretch replays nonoverlapping grains at the note's original pitch.
    // Live fades both edges of each restart over 1 ms.
    grainTime = (parameter*amount)/max(1,amount);
    // Keep the fractional frame when the grain boundary falls within one
    // floating-point unit of an integer. A one-frame restart error accumulates.
    blocks = floor(256*grainTime);
    coarse = blocks*(ma.SR/256);
    fine = fmod(coarse,1.0) + fmod(256*grainTime,1.0)*(ma.SR/256) - 1/max(speed,1e-8);
    grainEnd = max(1,floor(coarse)+fine);
    grainFrames = max(1,ceil(floor(grainTime*sourceRate+0.0001)*ma.SR/sourceRate-0.0001));
    withinGrain = fmod(age,grainFrames);
    grainStart = age-withinGrain;
    grainPos = speed*(withinGrain+grainStart/max(1,amount));
    grainFade = max(1,0.001*ma.SR/max(1e-8,speed));
    grainIn = ba.if(grainStart>0,min(1,withinGrain/grainFade),1);
    grainOut = min(1,max(0,(grainEnd-withinGrain)/grainFade));
    stretchGain = grainIn*grainOut*(grainPos<length);
    useGrains = fx.enabled(fx.stretch)*(amount>1);
    // Stretch, normal playback and the wrapping loop share the primary read.
    position = select2(useGrains,loopPos,grainPos);
    quantClock = fx.eightBitClock(age,pitchRatio(hitHz),amount);
    audio = (interpolate(index,length,position),interpolate(index,length,loopOther)) : mixStereo;
    mixStereo(l,r,loopL,loopR) = mix(l,loopL),mix(r,loopR);
    mix(x,y) = select2(useGrains,lerp(loopBlend,x,y),x*stretchGain);
    envelopeRate(hz) = select2(pitchEnvelope,1,max(1e-9,pitchRatio(hz)));
    envAge = age*envelopeRate(hitHz);
    attackFrames = max(1,attackTime(hitGain)*ma.SR);
    peak = int(attackFrames)/attackFrames;
    rise = min(peak,envAge/attackFrames);
    held = rise+(1-peak)*segmentProgress(envAge-attackFrames,max(1,holdTime(hitGain)*ma.SR));
    decayStart = attackTime(hitGain)+holdTime(hitGain);
    decayDuration = decayTime(hitGain);
    triggerEnv = held *
          exp(-9.70*max(0,envAge/ma.SR-decayStart)/max(1/ma.SR,decayDuration))
          *(envAge/ma.SR < decayStart+decayDuration);
    gateDecayAge = max(0,age-heldFrames)/ma.SR;
    gatePeak = min(1,heldFrames/attackFrames);
    // Release reaches the same absolute floor even when the key is lifted during attack.
    gateSlope = max(0,9.674+log(max(1e-12,gatePeak)));
    gateEnv = min(gatePeak,age/attackFrames)
              * exp(-gateSlope*gateDecayAge/max(1/ma.SR,decayDuration))*(gateDecayAge<decayDuration);
    env = select2(drumGate,triggerEnv,gateEnv);
    remainingFrames = (length-position)/max(0.0000001,speed);
    edgePhase = min(1,max(0,(1-remainingFrames/edgeFrames)/max(0.0000001,speed)));
    drumEdge = select2(edgePhase < 0.5,2*(1-edgePhase)^2,1-2*edgePhase^2);
    simpleLength = ceil(length/max(0.0000001,speed));
    inFrames = max(1,ceil(fadeIn*ma.SR));
    outFrames = max(1,ceil(fadeOut*ma.SR));
    // Live uses a 1 ms anti-click ramp at the end of a normal one-shot.
    // A region too short for the full ramp uses its saved envelope fades.
    shortRegion = simpleLength <= fadeTime+inFrames;
    fadeEnd = select2(shortRegion, (simpleLength-age)/max(fadeTime+1,outFrames),
                      (simpleLength-age-2)/outFrames);
    simpleEdge = fadeInGain(age,inFrames) * min(1,max(0,fadeEnd));
    alive = select2(fx.enabled(fx.stretch),position<length,nominal<fx.renderLength(length,amount));
    cutoff = min(0.49*ma.SR,max(5,filterHz*pow(2,8*modulate(0,hitGain))));
    channel(x) = fx.shape(x,age,pitchRatio(hitHz),decayDuration,quantClock,amount,parameter)*amp
                 : filterSample(cutoff) : simpleShape(simpleCutoff);
    simpleCutoff = min(0.49*ma.SR,max(10,filterHz*keyScale(hitHz)*pow(2,velocityOctaves(hitGain))));
    amp = select2(drum,simpleEdge,drumEdge)*fadeGain*active*alive*level*layerGain(hitHz,hitGain)
          *sampleNormalization(drum)*velocityGain(hitGain)*select2(drum,1,env);
};
