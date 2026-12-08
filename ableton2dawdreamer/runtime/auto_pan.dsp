import("stdfaust.lib");
rate = hslider("rate",1,0.00001,1000,0.000001);
syncBase = nentry("sync_base",0,0,1000,.000001);
depth = hslider("amount",0.5,0,1,0.000001);
phase = hslider("phase",180,0,360,0.001)/360;
phaseOffset = hslider("phase_offset",0,0,360,0.001)/360;
spin = hslider("spin",0,0,.5,.00001);
shape = hslider("shape",0,-1,1,.00001);
waveIndex = nentry("waveform",0,0,8,1);
attack = hslider("attack",0,0,5,.00001);
polarity = 1-2*checkbox("invert");
trem = checkbox("tremolo");
harmonic = checkbox("harmonic");
vintage = checkbox("vintage");
pause = checkbox("pause_in_silence");

sharpen(x,s) = x*(1+k)/(1+k*abs(x)) with { k = 100*max(0,s)^3; };
triangle(p) = 1-4*abs(p-.5);
shark(p,hz) = (2*(p>=.5)-1) : si.smooth(ba.tau2pole(1/(10*log(2)*hz)));
periodic(p,hz) = ba.selectn(6,min(waveIndex,5),cos(2*ma.PI*p),0-triangle(p),
                            shark(p,hz),2*p-1,1-2*p,1-2*(p>=.5));
randomWave(p,seed) = select2(waveIndex==8,previous+(target-previous)*weight,target) with {
    weight = select2(waveIndex==7,p,select2(p<.5,1-2*(1-p)^2,2*p*p));
    step(last) = ba.if(ba.time==0,seed,ba.if(p<p',1103515245*int(last)+12345,last));
    state = step ~ _;
    previous = float(state)/2147483648.0;
    target = float(1103515245*int(state)+12345)/2147483648.0;
};
tremolo(p) = select2(shape<0,sharpen(triangle(ma.frac(p+.25)),shape),skewed)
with {
    peak = .25*max(0,1+2*shape);
    middle = (1-2*p)/max(.5,1-2*peak);
    edges = select2(p<peak,(p-1)/max(1e-8,peak),p/max(1e-8,peak));
    triangular = select2((p<peak)|(p>1-peak),middle,edges);
    bend = max(0,-2*shape-1);
    ramp = 2*((1-bend)*(1-p)+bend*(1-p)^4)-1;
    skewed = select2(shape<=(-.5),triangular,ramp);
};
process(l,r) = channel(0,l), channel(1,r) with {
    audible = level>1e-12;
    active = ba.countdown(4,audible)>0;
    clock = select2(pause,1,active) : (+) ~ _ : mem;
    phaseOf(frames,hz) = ma.frac(((frames-frames%int(ma.SR))/ma.SR)*hz+frames%int(ma.SR)*hz/ma.SR);
    resume = ba.time : ba.sAndH(active>active');
    phaseAt(hz) = select2((syncBase>0)&pause,phaseOf(clock,hz),
        phaseOf(resume,syncBase)+phaseOf(ba.time-resume,hz));

    level = max(abs(l),abs(r));
    peak = follow ~ _ with { follow(last) = max(last*ba.tau2pole(.045), last+(level-last)*(1-ba.tau2pole(.0005))); };
    transient = (level>.002) & (level>4*peak');
    awake = ba.countdown(int(.1*ma.SR),audible)>0;
    onset = (transient>transient') | (awake>awake');
    age = (+(1) : *(1-onset)) ~ _;
    ramp = select2(attack>0,1,min(1,age/max(1,attack*ma.SR)));
    speed(right) = rate*select2(right,1/(1+spin),1+spin);
    p(right) = ma.frac(phaseAt(speed(right))+phaseOffset+right*phase);
    noisePhase = phaseAt(rate);
    shared = 4*abs(phase-.5)-1;
    leftNoise = randomWave(noisePhase,718329331);
    random(right) = select2(right,leftNoise,shared*leftNoise+(1-abs(shared))*randomWave(noisePhase,1389722319));
    pan(right) = sharpen(select2(waveIndex>=6,periodic(p(right),speed(right)),random(right)),shape);
    wave(right) = polarity*ramp*select2(trem,pan(right),tremolo(p(0))) : si.smooth(ba.tau2pole(1/(2*ma.PI*150)));
    gain(w) = sqrt(2)*sin(ma.PI*.25*(1+w));
    vintageGain(g,x) = .6594*g + 3.533*e^3.22/(1+11.72*abs(x)*e^.692)
    with { e = max(0,g-.7); };
    modulate(w,x) = x*select2(trem*vintage,1-depth+depth*g,.7*(1-depth)+depth*vintageGain(g,x))
    with { g = gain(w); };
    channel(right,x) = select2(trem*harmonic,modulate(w,x),modulate(w,low)+modulate(-w,high))
    with {
        low = x : fi.lowpass(2,600) : fi.lowpass(2,600);
        high = x : fi.highpass(2,600) : fi.highpass(2,600);
        w = wave(right);
    };
};
