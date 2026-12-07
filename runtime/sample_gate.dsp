import("stdfaust.lib");
import("sample_common.lib");

playableVoice(freq,gain,gate,direct) = audio : sampleOutput,sampleOutput :
    panSample(simplerPan(freq),lfo*lfoPan) with {
    sliceIndex = sliceKey(freq);
    slicing = sliceCount>0;
    sliceIndexSaved = int(max(0,min(63,ba.sAndH(trigger,clampSlice(sliceIndex)))));
    sliceValid = ba.sAndH(trigger,validSlice(sliceIndex));
    classic = checkbox("classic");
    loopFrames = nentry("loopFrames",0,0,1e9,1);
    loopFade = nentry("loopFade",0,0,1,0.00001);
    equalPower = checkbox("equalPower");
    attack = nentry("attack",0.001,0,60,0.00001);
    decay = nentry("decay",0,0,60,0.00001);
    sustain = nentry("sustain",1,0,1,0.00001);
    release = nentry("release",0.001,0,60,0.00001);
    attackSlope = nentry("attackSlope",0,-1,1,0.00001);
    decaySlope = nentry("decaySlope",0,-1,1,0.00001);
    releaseSlope = nentry("releaseSlope",0,-1,1,0.00001);
    fadeIn = nentry("fadeIn",0,0,60,0.00001);
    fadeOut = nentry("fadeOut",0,0,60,0.00001);

    filterAmount = nentry("filterAmount",0,-72,72,0.001);
    filterAttack = nentry("filterAttack",0,0,60,0.00001);
    filterDecay = nentry("filterDecay",0.6,0,60,0.00001);
    filterRelease = nentry("filterRelease",0.05,0,60,0.00001);
    filterHold = nentry("filterHold",0,0,1,0.001);
    filterMod = envelope(1,filterAttack,filterDecay,filterRelease,0,1,filterHold,0,0,0.875,0.917);
    pitchAmount = nentry("pitchAmount",0,-48,48,0.001);
    pitchMod = envelope(2,
        nentry("pitchAttack",0,0,60,0.00001),nentry("pitchDecay",0,0,60,0.00001),
        nentry("pitchRelease",0,0,60,0.00001),nentry("pitchAttackLevel",0,-1,1,0.00001),
        nentry("pitchDecayLevel",1,-1,1,0.00001),nentry("pitchSustain",0,-1,1,0.00001),
        nentry("pitchReleaseLevel",0,-1,1,0.00001),nentry("pitchAttackSlope",0,-1,1,0.00001),
        0.91*nentry("pitchDecaySlope",1,-1,1,0.00001),
        0.91*nentry("pitchReleaseSlope",1,-1,1,0.00001));
    lfoPitch = nentry("lfoPitch",0,0,1,0.001);
    lfoVolume = nentry("lfoVolume",0,0,1,0.001);
    lfoPan = nentry("lfoPan",0,0,1,0.001);
    lfoFilter = nentry("lfoFilter",0,0,24,0.001);
    lfoRate = nentry("lfoRate",1,0.001,1000,0.001);
    lfoAttack = nentry("lfoAttack",0,0,60,0.00001);
    lfoReset = checkbox("lfoReset");
    lfoShape = nentry("lfoShape",0,0,5,1);
    lfoOffset = nentry("lfoOffset",0,0,360,0.01);
    lfoKey = nentry("lfoKey",0,0,1,0.0001);
    lfoAge = select2(lfoReset,ba.time,age);
    lfoCycles = lfoAge*lfoRate*pow(max(1,freq)/261.625565,lfoKey)/ma.SR + lfoReset*lfoOffset/360;
    lfoPhase = ma.frac(lfoCycles);
    randomLfo = 2*ma.frac(sin(78.67*floor(lfoCycles)+13.31*freq)*19367.1)-1;
    lfoWave = ba.selectn(6,int(lfoShape))(sin(2*ma.PI*lfoPhase),2*(lfoPhase<0.5)-1,
        1-4*abs(lfoPhase-0.5),1-2*lfoPhase,2*lfoPhase-1,randomLfo);
    lfo = lfoWave*min(1,age/max(1,lfoAttack*ma.SR));
    filterHz = min(0.49*ma.SR,max(10,baseFilterHz*keyScale(freq)*
        pow(2,(filterAmount*filterMod+lfoFilter*lfo)/12+velocityOctaves(hitGain))));

    trigger = gate > gate';
    speed = playbackSpeed(freq,slicing);
    age = framesSince(trigger);
    releaseAge = framesSince(gate);
    length = sampleLength(sliceIndexSaved);
    instantSpeed = speed*pow(2,0.7*lfoPitch*lfo+pitchAmount*pitchMod/12);
    raw = playbackPosition(trigger,age*speed,instantSpeed,(lfoPitch>0)|(pitchAmount!=0)|direct);
    crossfade = min(loopFrames*0.5,loopFrames*loopFade);
    period = max(1,loopFrames);
    loopStart = length-loopFrames;
    wrapped = loopStart+period*ma.frac((raw-length)/period);
    position = select2((loopFrames>0)&(raw>=length),raw,wrapped);

    mix = min(1,max(0,(position-length+crossfade)/max(1,crossfade)));
    dry = select2(equalPower,1-mix,cos(mix*ma.PI/2));
    wet = select2(equalPower,mix,sin(mix*ma.PI/2));
    mixStereo(l,r,loopL,loopR) = l*dry+loopL*wet,r*dry+loopR*wet;
    audio = (interpolate(sliceIndexSaved,length,position),
             interpolate(sliceIndexSaved,length,loopStart-crossfade+mix*crossfade)) : mixStereo;

    seconds = age/ma.SR;
    rise = min(1,seconds/max(1/ma.SR,attack));
    fall = segmentProgress(seconds-attack,max(1/ma.SR,decay));
    curve(p, shape) = select2(abs(shape)>0.0001,p,(1-exp(-safe*p))/(1-exp(-safe)))
    with { safe = select2(abs(shape)>0.0001,0.001,10*shape); };
    ads = attackDecay(curve(rise,attackSlope),curve(fall,0.875*decaySlope),sustain);
    ampEnv = envelope(0,attack,decay,release,0,1,sustain,0,
                      attackSlope,0.875*decaySlope,0.917*releaseSlope);
    fade = fadeInGain(age,max(1,fadeIn*ma.SR))
        * min(1,max(0,(length-position)/max(1e-9,speed)/max(1,fadeOut*ma.SR)));
    heldAmp = select2(classic,fade,ads);
    released = min(1,releaseAge/max(1,release*ma.SR));
    releaseCurve = select2(classic,released,curve(released,0.917*releaseSlope));
    gateEnv = select2(classic & ((envMode(0)!=0)|(envVelocity(0)!=0)),
                      releaseFromGate(gate,heldAmp,releaseCurve),ampEnv);
    everTriggered = (max(trigger)) ~ _;
    sliceEnv = everTriggered*sliceValid*min(1,max(0,(length-position)/max(1,speed*ma.SR*0.001)));
    env = select2(slicing,gateEnv,sliceEnv);
    hitGain = ba.sAndH(trigger,gain);
    amp = level*layerGain(freq,hitGain)*env*(position<length)*sampleNormalization(classic)*velocityGain(hitGain);
    volumeMod = 1-lfoVolume*(1-lfo)*0.5;
    sampleOutput = *(amp*volumeMod) : simpleShape(filterHz);

    envMode(0) = nentry("ampEnvMode",0,0,4,0.00001);
    envVelocity(0) = nentry("ampEnvVelocityTime",0,-1,1,0.00001);
    envLoop(0) = nentry("ampEnvLoopTime",0.1,0,20,0.00001);
    envPeriod(0) = nentry("ampEnvPeriod",0.125,0,100000,0.00001);
    envMode(1) = nentry("filterEnvMode",0,0,4,0.00001);
    envVelocity(1) = nentry("filterEnvVelocityTime",0,-1,1,0.00001);
    envLoop(1) = nentry("filterEnvLoopTime",0.1,0,20,0.00001);
    envPeriod(1) = nentry("filterEnvPeriod",0.125,0,100000,0.00001);
    envMode(2) = nentry("pitchEnvMode",0,0,4,0.00001);
    envVelocity(2) = nentry("pitchEnvVelocityTime",0,-1,1,0.00001);
    envLoop(2) = nentry("pitchEnvLoopTime",0.1,0,20,0.00001);
    envPeriod(2) = nentry("pitchEnvPeriod",0.125,0,100000,0.00001);
    envelope(i,a,d,r,initial,peak,hold,final,up,down,out) = select2(held,tail,value)
    with {
        scale = pow(2,8*envVelocity(i)*(70/127-hitGain));
        attackFrames = max(1,a*ma.SR*scale);
        decayFrames = max(1,d*ma.SR*scale);
        releaseFrames = max(1,r*ma.SR*scale);
        endDecay = attackFrames+decayFrames;
        mode = envMode(i);
        returnFrames = max(1,envLoop(i)*ma.SR*scale);
        period = max(1,envPeriod(i)*ma.SR);
        start = ba.sAndH(trigger,ba.time);
        syncOffset = round(start/period)*period+period-start;
        firstRepeat = select2(mode==3,period,syncOffset);
        repeatAge = select2(age>=round(firstRepeat),age,age-round(firstRepeat+
            max(0,floor((age+0.5-firstRepeat)/period))*period));
        cycleAge = fmod(float(age),endDecay+returnFrames);
        timeline = ba.selectn(5,int(mode))(age,cycleAge,repeatAge,repeatAge,age);
        cursor = max(0,timeline-(i==2)*round(0.0004*ma.SR));
        held = select2(mode==4,gate,(age<endDecay)&everTriggered);
        loopLevel = lerp(segmentProgress(cursor-endDecay,returnFrames),hold,initial);
        repeated = ((mode==2)|(mode==3)) & (age>=round(firstRepeat));
        value = advance ~ _
        with {
            advance(previous) = select2((mode==1)&(cursor>=endDecay),fallLevel,loopLevel)
            with {
                base = select2(repeated,initial,ba.sAndH(repeated & (timeline==0),previous));
                riseLevel = lerp(curve(min(1,cursor/attackFrames),up),base,peak);
                fallLevel = lerp(curve(segmentProgress(cursor-attackFrames,decayFrames),down),riseLevel,hold);
            };
        };
        releaseStart = ba.sAndH(held'>held,value');
        releasedAge = max(0,framesSince(held)-(i==2)*round(0.00085*ma.SR));
        tail = lerp(curve(min(1,releasedAge/releaseFrames),out),releaseStart,final);
    };
};
// Keep quiet releases above Faust voice reclamation threshold before mixing.
voiceScale = 1024;
process = playableVoice(freq,gain,gate,0) : *(voiceScale),*(voiceScale);
effect = /(voiceScale),/(voiceScale);
