import("stdfaust.lib");
freq = hslider("freq",440,1,24000,0.01);
gain = hslider("gain",1,0,1,0.001);
gate = button("gate");

phasor(reset,step) = advance ~ _ with {
    advance(previous) = select2(reset,ma.frac(previous+step),0);
};
triangleAt(phase) = 1-4*abs(ma.frac(phase+0.25)-0.5);
bandlimitedSaw(ramp,step) = 2*ramp-1-os.polyblep(step,ramp);
saturatedSine(sine) = ma.tanh(2*sine)/ma.tanh(2);

releaseLimit = .001;
// A resetting oscillator fades an unfinished release before restarting.
// A free-running one attacks from the current envelope level.
ampEnvelope(gateSignal,resetPhase) = advance ~ (_,_) with {
    attack = nentry("attack",0.001,0,60,0.00001);
    decay = nentry("decay",0.6,0,60,0.00001);
    sustain = nentry("sustain",0.7,0,1,0.00001);
    release = nentry("release",0.6,0,60,0.00001);
    advance(held,last) = down,level with {
        ringing = last>releaseLimit;
        fading = resetPhase & (gateSignal>0) & (held==0) & ringing;
        down = (gateSignal>0) & (fading==0);
        rising = down>held;
        start = ba.sAndH(rising,last*(resetPhase==0));
        frames = max(1,ba.sAndH(rising,attack)*ma.SR);
        elapsed = down : +~(*(down));
        ramp = start + (1-start)*min(1,elapsed/frames);
        tau = select2(down,select2(fading,release,0.001),decay)/log(1000);
        target = down*sustain;
        // Integrate the change directly. Rounding a pole near one shifts
        // the frame at which a free-running oscillator goes to sleep.
        delta = (target-last)/max(1,.5+tau*ma.SR);
        level = select2(down & (elapsed-1<frames),last+delta*(ringing|down|resetPhase),ramp);
    };
};

driftVoice(freq,gain,gateSignal,resetPhase,initialPhase) =
    ampEnvelope(gateSignal,resetPhase) : tone(freq,gain,gateSignal,resetPhase,initialPhase);
tone(freq,gain,gateSignal,resetPhase,initialPhase,gate,env) = voice*active,active with {
    noteTrigger = (gate>gate')|(gateSignal>1);
    master = hslider("master",1,0,64,.00001);
    transpose = hslider("transpose",0,-48,48,.001);
    level = master*nentry("level",1,0,64,0.00001);
    sensitivity = nentry("sensitivity",0,0,1,0.001);
    tune = transpose+nentry("tune",0,-72,84,1);
    f = min(0.45*ma.SR,freq*pow(2,(tune+pitchOffset)/12));
    // A negative initial phase continues the running oscillator.
    step = 2*ma.PI*f/ma.SR;
    runPhase = resetPhase | active | active';
    phaseStep = (step*runPhase)';
    restart = (initialPhase>=0) | (resetPhase*noteTrigger);
    advance(prev) = select2(restart,prev+phaseStep-2*ma.PI*(prev+phaseStep>=2*ma.PI),
                             2*ma.PI*max(0,initialPhase));
    phase = ma.frac((advance ~ _)/(2*ma.PI)+2.2*f/ma.SR);
    saw = bandlimitedSaw(ma.frac(phase+0.5),f/ma.SR);
    tri = triangleAt(phase);
    triangle = checkbox("triangle");
    baseShape = nentry("shape",0,0,1,0.0001);
    shapeMod = nentry("shapeMod",0,-1,1,0.0001);
    shapeSource = nentry("shapeSource",0,0,6,1);
    shapeSignal = modSource(shapeSource);
    shape = min(1,max(0,baseShape+shapeMod*shapeSignal+matrix(1)));
    wave1 = nentry("wave1",-1,-1,6,1);
    breakpoint = 0.5 + 0.47*shape;
    warp(p) = select2(p < breakpoint,
                     0.5+0.5*(p-breakpoint)/(1-breakpoint),
                     0.5*p/breakpoint);
    shapedRamp = ma.frac(phase*(1+10*shape)+0.5);
    shapedStep = min(0.45,(1+10*shape)*f/ma.SR);
    shapedSine = sin(2*ma.PI*warp(phase));
    sinePhase = warp(ma.frac(phase-1.2*f/ma.SR));
    sinePartial(n) = sin(2*ma.PI*n*sinePhase)*(n*f<0.45*ma.SR)/(n*n*n);
    // Oscillator A's sine bypass path has a lower gain than its filter feed.
    sine = select2(bypass1,1,0.67666)*sum(i,9,sinePartial(2*i+1));
    triangleFold = (1+7*shape)*abs(tri);
    shapedTri = ma.signum(tri)*(1-abs(2*ma.frac(triangleFold/2)-1));
    shark = 0.7*shapedTri + 0.3*(2*shapedRamp-1);
    pulseWave(p,w,dp) = 2*(p<w)-1 + os.polyblep(dp,p)-os.polyblep(dp,ma.frac(p-w));
    pulse = pulseWave(phase,0.5-0.47*shape,f/ma.SR);
    rectangle = pulseWave(phase,0.25+0.22*shape,f/ma.SR);
    wave = select2(wave1>=0,select2(triangle,saw,tri),
                   ba.selectn(7,int(max(0,wave1)))(sine,shapedTri,shark,saturatedSine(shapedSine),
                       bandlimitedSaw(shapedRamp,shapedStep),pulse,rectangle));
    wave2 = nentry("wave2",0,0,4,1);
    tune2 = transpose+nentry("tune2",0,-84,96,0.001);
    level2 = master*nentry("level2",0,0,64,0.00001);
    noiseLevel = master*nentry("noiseLevel",0,0,64,0.00001);
    f2 = min(0.45*ma.SR,freq*pow(2,(tune2+pitchOffset+12*matrix(3))/12));
    step2 = f2/ma.SR;
    phase2 = phasor(resetPhase*noteTrigger,step2*runPhase);
    sine2 = sin(2*ma.PI*phase2);
    // The selected sine waveform carries a small, in-phase odd harmonic series.
    sineBPartial(n) = 1.019/(n*(n*n-0.42))*sin(2*ma.PI*n*phase2)*(n*f2<0.45*ma.SR);
    sineB = 1.035*(sine2+sum(i,8,sineBPartial(2*i+3)));
    osc2 = ba.selectn(5,int(wave2))(sineB,triangleAt(phase2),saturatedSine(sine2),
        bandlimitedSaw(ma.frac(phase2+0.5),step2),pulseWave(phase2,0.25,step2));
    baseCutoff = nentry("cutoff",20000,20,20000,0.01);
    tracking = nentry("tracking",0,0,1,0.001);
    cutoff = min(0.49*ma.SR,max(5,baseCutoff*pow(freq/440,tracking)*pow(2,cutoffOffset)));
    res = min(0.7,max(0,nentry("resonance",0,0,0.7,0.0001)+centeredMatrix(6)));
    q = 1/(2.385-2.4*res);
    filterHz = ma.SR/ma.PI * atan(ma.PI*cutoff*(1.013-0.07*res*res)/ma.SR);
    age = gate : +~(*(gate));
    modAttack = nentry("modAttack",0,0,60,0.00001);
    modDecay = nentry("modDecay",0,0,60,0.00001);
    modSustain = nentry("modSustain",0,0,1,0.00001);
    modRelease = nentry("modRelease",0,0,60,0.00001);
    modPole = ba.tau2pole(max(1/ma.SR,select2(gate,modRelease,modDecay))/log(1000));
    modEnv = advanceMod ~ _ with {
        target = gate*modSustain;
        frames = modAttack*ma.SR;
        advanceMod(previous) = select2(gate & (age<=frames),target+modPole*(previous-target),age/max(1,frames));
    };
    matrixAmount(i) = nentry("matrixAmount%i",0,-1,1,0.0001);
    matrixSource(i) = nentry("matrixSource%i",0,0,6,1);
    matrixTarget(i) = nentry("matrixTarget%i",0,0,10,1);
    matrixFrom(d,source) = contribution(1) + contribution(2) + contribution(3)
    with { contribution(i) = (matrixTarget(i)==d)*matrixAmount(i)*source(matrixSource(i)); };
    matrix(d) = matrixFrom(d,modSource);
    // Matrix filter offsets center velocity at one half and key at A4.
    centeredSource(i) = select2(i==3,modSource(i)-0.5*(i==4),log(max(1,freq)/440)/(10*log(2)));
    centeredMatrix(d) = matrixFrom(d,centeredSource);
    bipolarSource(i) = (i==2)|(i==3);
    gainSource(i) = min(1,max(0,modSource(i)*(1-0.5*bipolarSource(i))+0.5*bipolarSource(i)));
    attenuation(i,a) = abs(a)*select2(a<0,1-gainSource(i),gainSource(i));
    // Concurrent wheel and pressure routes attenuate the gain independently.
    routeGain(d,i) = 1-(matrixTarget(i)==d)*attenuation(matrixSource(i),matrixAmount(i));
    matrixGain(d) = routeGain(d,1) * routeGain(d,2) * routeGain(d,3);
    // The clock sources are independent of both oscillator phases.
    modulationSource(second,osc,i) = ba.selectn(7,int(i))(env,second,osc,keyMod,gain,wheel,pressure);
    clockStep(rate,ratio,mod) = min(0.45,rate*pow(2,4*mod)*select2(ratio,1,freq)/ma.SR);
    cycleEnabled = checkbox("cycleEnabled");
    cycleRate = nentry("cycleRate",5,0.001,1700,0.001);
    cycleRatio = checkbox("cycleRatio");
    cycleTilt = nentry("cycleTilt",0.5,0,1,0.001);
    cycleHold = nentry("cycleHold",0,0,1,0.001);
    cyclePhase = phasor(noteTrigger,clockStep(cycleRate,cycleRatio,matrixFrom(9,modulationSource(modEnv,0))));
    riseEnd = max(0.0001,cycleTilt*(1-cycleHold));
    fallStart = min(0.9999,riseEnd+cycleHold);
    cycling = min(1,min(cyclePhase/riseEnd,(1-cyclePhase)/(1-fallStart)));
    env2 = select2(cycleEnabled,modEnv,cycling);
    keyMod = min(1,max(-1,log(max(1,freq)/261.625565)/log(4)));
    lfoShape = nentry("lfoShape",0,0,8,1);
    lfoReset = checkbox("lfoReset");
    lfoRate = nentry("lfoRate",1,0.001,1700,0.001);
    lfoAmount = nentry("lfoAmount",0,0,1,0.001);
    lfoAmountMod = nentry("lfoAmountMod",0,-1,1,0.001);
    lfoAmountSource = nentry("lfoAmountSource",0,0,7,1);
    keyDepth = min(1,max(0,(freq-261.625565)/9000));
    wheel = nentry("midiWheel",0,0,1,0.000001);
    pressure = nentry("midiPressure",0,0,1,0.000001);
    depthSource = ba.selectn(8,int(lfoAmountSource))(env,env2,0,keyDepth,gain,wheel,pressure,0);
    directedDepth = select2(lfoAmountMod<0,depthSource,1-depthSource);
    lfoDepth = lfoAmount*(1-abs(lfoAmountMod)*(1-directedDepth));
    lfoRatio = checkbox("lfoRatio");
    lfoStep = clockStep(lfoRate,lfoRatio,matrixFrom(8,modulationSource(env2,0)));
    lfoPhase = phasor(lfoReset*noteTrigger,lfoStep);
    wrappedLfo = (lfoPhase<lfoPhase') & (1-lfoReset*noteTrigger);
    cycleNumber = (+(wrappedLfo)*(1-lfoReset*noteTrigger)) ~ _;
    randomPhase(n) = 2*ma.frac(sin(71.74*n+freq*13.1+noteClock*235.8)*4379.19)-1;
    randomNow = randomPhase(cycleNumber);
    smoothPhase = lfoPhase*lfoPhase*(3-2*lfoPhase);
    wandering = randomNow+(randomPhase(cycleNumber+1)-randomNow)*smoothPhase;
    oneShot(prev) = select2(noteTrigger,min(1,prev+lfoStep),0);
    oneShotPhase = oneShot ~ _;
    lfo = lfoDepth*ba.selectn(9,int(lfoShape))(cos(2*ma.PI*lfoPhase),
        1-4*abs(lfoPhase-0.5),2*lfoPhase-1,1-2*lfoPhase,2*(lfoPhase<0.5)-1,
        randomNow,wandering,1-oneShotPhase,exp(-6.91*oneShotPhase)*(oneShotPhase<1));
    modSource = modulationSource(env2,lfo);
    pitchSource(i) = (1+(i>=5))*modSource(i);
    pitchMod = pitchRoute(1)+pitchRoute(2);
    pitchRoute(i) = nentry("pitchMod%i",0,-1,1,0.0001)*pitchSource(nentry("pitchSource%i",0,0,6,1));
    cutoffAmount(i) = nentry("cutoffMod%i",0,-1,1,0.0001);
    cutoffRoute(i) = cutoffAmount(i)*modSource(nentry("cutoffSource%i",0,0,6,1));
    cutoffMod = cutoffRoute(1)+cutoffRoute(2);
    driftDepth = nentry("driftDepth",0,0,1,0.0001);
    driftClock = nentry("driftClock",0,0,1000000,0.0001);
    noteClock = ba.sAndH(noteTrigger,driftClock);
    driftSeed = ma.frac(sin(freq*19.13+gain*73.9+noteClock*371.9)*4137.22);
    wander = sin(2*ma.PI*(age/ma.SR*(0.06+0.13*driftSeed)+driftSeed));
    bend = nentry("midiBend",0,-1,1,0.000001)*nentry("bendRange",0,0,48,0.001);
    pitchOffset = bend + 12*pitchMod + driftDepth*(0.1*(2*driftSeed-1)+0.08*wander);
    cutoffOffset = 10*(cutoffMod+centeredMatrix(5)) + 0.1*driftDepth*wander;
    // Counteract the high-frequency droop of the discrete oscillator and low-pass.
    compensate(x) = x' - 0.156*(x-2*x'+x'');
    typeII = checkbox("filterTypeII");
    // The two Type II stages have different pole frequencies and damping.
    tuneTypeII(low, middle, high) = low+(middle-low)*min(1,res/0.3)
                                        +(high-middle)*max(0,res/0.3-1);
    typeIICutoff1 = min(0.475*ma.SR,tuneTypeII(0.656,0.810,0.785)*filterHz);
    typeIICutoff2 = min(0.475*ma.SR,tuneTypeII(1.60,1.229,1.356)*filterHz);
    qTypeIICascade1 = tuneTypeII(0.592,0.996,1.394);
    qTypeIICascade2 = tuneTypeII(0.556,1.268,1.631);
    gainTypeII = tuneTypeII(0.822,0.840,0.861);
    clipDrive = 0.25+0.2*res;
    softClip(x) = ma.tanh(clipDrive*x)/clipDrive;
    // A time-varying direct-form biquad can accumulate excess state when the
    // cutoff moves at audio rate. Keep the calibrated static path and use a
    // state-variable integrator when the cutoff has a modulation source.
    filterAmount(i) = abs(matrixAmount(i))*(matrixTarget(i)>=5)*(matrixTarget(i)<=7);
    filterMatrix = filterAmount(1) + filterAmount(2) + filterAmount(3);
    modulated = (abs(cutoffAmount(1)) + abs(cutoffAmount(2)) + driftDepth + filterMatrix) > 0;
    lowA(fc,quality,x) = select2(modulated,fi.resonlp(fc,quality,1,x),fi.svf.lp(fc,quality,x));
    lowPass(x) = select2(typeII,lowA(filterHz,q,x),
         x : lowA(typeIICutoff1,qTypeIICascade1) : lowA(typeIICutoff2,qTypeIICascade2) : *(gainTypeII) : softClip);
    baseHighpass = nentry("highpass",10,9.99,20480,0.01);
    highpass = min(0.48*ma.SR, max(10,max(20.7,baseHighpass)*pow(2,10*centeredMatrix(7))));
    highpassQ = 1.41+0.062*min(1,max(0,(highpass-20.7)/40));
    // Keep a sleeping oscillator's last sample out of the filter.
    filterVoice = *(active) : compensate : lowPass : fi.svf.hp(highpass,highpassQ) : fi.low_shelf1(0.22,176);
    bypass1 = checkbox("bypass1");
    bypass2 = checkbox("bypass2");
    bypassNoise = checkbox("bypassNoise");
    osc1Modulated = wave*matrixGain(0);
    osc1Filtered = select2(bypass1,osc1Modulated:filterVoice,osc1Modulated);
    osc2Signal = osc2*(level2*matrixGain(2));
    noiseSignal = no.noise*(0.326*noiseLevel*matrixGain(4));
    additionalFiltered = osc2Signal*(1-bypass2)+noiseSignal*(1-bypassNoise) : filterVoice;
    additionalBypass = osc2Signal*bypass2+noiseSignal*bypassNoise;
    velocity = 1-sensitivity+sensitivity*gain;
    voice = (osc1Filtered*(0.58*level*velocity*env)
            + (additionalFiltered+additionalBypass)*(0.58*(velocity*env)))*matrixGain(10);
    active = gate | (env > releaseLimit);
};
polyPhaseReset = checkbox("polyPhaseReset");
process = driftVoice(freq,gain,gate,polyPhaseReset,-1);
effect = _,! <: _,_;

// Each stacked layer has independent oscillator, filter, and envelope state.
voiceDepth = nentry("voiceDepth",0,0,1,0.0001);
stackPhaseReset = checkbox("stackPhaseReset");
pitched(f,v,g,semitones) = driftVoice(f*pow(2,semitones/12),v,g,stackPhaseReset,-1) : _,!;
monoPhaseReset = checkbox("monoPhaseReset");
monoLayer(f,v,g) = driftVoice(f,v,g,monoPhaseReset,-1) : _,!;
monoStack(f,v,g) = (1+0.66*voiceDepth)*(
      (1-0.65*voiceDepth)*monoLayer(f,v,g)
      + 2.04*voiceDepth*monoLayer(f*0.5,v,g)
      + extra*(monoLayer(f*pow(2,-12.05/12),v,g)+monoLayer(f*pow(2,0.08/12),v,g)))
with {
    extra = max(0,2*voiceDepth-1)*0.15;
};
unisonStack(f,v,g) = stackGain*(outerHigh+innerHigh+innerPan*innerLow+outerPan*outerLow),
                     stackGain*(outerLow+innerLow+innerPan*innerHigh+outerPan*outerHigh)
with {
    stackGain = 0.48;
    outerPan = 1-voiceDepth;
    innerPan = 1-0.577*voiceDepth;
    innerGain = 1-0.075*voiceDepth;
    outerLow = pitched(f,v,g,-0.42*voiceDepth);
    innerLow = innerGain*pitched(f,v,g,-0.21*voiceDepth);
    innerHigh = innerGain*pitched(f,v,g,0.21*voiceDepth);
    outerHigh = pitched(f,v,g,0.42*voiceDepth);
};
stereoStack(f,v,g) = (left+right + voiceDepth*(left-right))*0.5,
                     (left+right - voiceDepth*(left-right))*0.5
with {
    left = pitched(f,v,g,-0.02*voiceDepth*nentry("driftDepth",0,0,1,0.0001));
    right = pitched(f,v,g,0.02*voiceDepth*nentry("driftDepth",0,0,1,0.0001));
};
