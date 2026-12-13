import("stdfaust.lib");

// The host supplies the static patch p. Each oscillator can feed either
// filter. The first filter can also feed the second before either VCA.
freq = hslider("freq",440,1,24000,.01);
effect = _,_;
gain = hslider("gain",1,0,1,.001);
gate = button("gate");
clip(x) = min(1,max(0,x));
bipolar(x) = x*abs(x);
ratio(st) = pow(2,st/12);
angle(x) = clip(x)*ma.PI/2;
rise(t,delay,fade) = clip((t-delay)/max(1/ma.SR,fade));

// A finite exponential segment reaches its target precisely at the deadline.
segment(t,exponential) = select2(exponential,clip(t),
    (1-exp(-3.5*clip(t)))/(1-exp(-3.5)));
envelope(i,gateSignal,v) = level * ba.db2linear(24.08*p.velocity(i)*velocity) with {
    g = gateSignal>0;
    reset = (g>g') | ((gateSignal>1) & (1-p.legato(i)));
    velocity = (127*v-64)/63;
    a = p.attack(i)*ratio(-48*velocity*p.attackVelocity(i));
    d = p.decay(i);
    r = p.release(i);
    s = p.sustain(i);
    shape(t) = segment(t,p.exponential(i));
    held = ((+(1)*(1-reset)) ~ _) / ma.SR;
    loop = p.loop(i);
    period = a+d+(loop==2)*r;
    cycle = held-period*floor(held/period);
    age = select2((loop==1)|(loop==2),held,cycle);
    attack = shape(age/a);
    decay = 1-(1-s)*shape((age-a)/d);
    sustain = s*(1-shape(max(0,age-a-d)/max(.0001,p.sustainTime(i))));
    after = select2(p.sustainTime(i)>0,s,sustain);
    repeatStart = (loop==1)*(held>period)*s;
    peak = repeatStart+(1-repeatStart)*attack;
    sustainStage = select2(loop==2,after,s*(1-shape((age-a-d)/r)));
    target = select2(age<a,select2(age<a+d,sustainStage,decay),peak);
    down = select2(p.freeRun(i),g,(held<a+d) & ((max(reset) ~ _)>0));
    offTime = ((+(1)*(1-down)) ~ _) / ma.SR;
    last = ba.sAndH(down<down',target');
    level = select2(down,last*(1-shape(offTime/r)),target);
};

phase(f,reset) = os.hsp_phasor(1,min(.47*ma.SR,f),reset,0);
lfo(i,t,trigger) = lfoSwitch(p.lfo(i),i,t,trigger);
lfoSwitch(0,i,t,trigger) = 0;
lfoSwitch(1,i,t,trigger) = rise(t,p.lfoDelay(i),p.lfoFade(i))*wave with {
    u = ma.frac(phase(p.lfoHz(i),trigger*p.lfoReset(i))+p.phase(i));
    random = no.noise : ba.sAndH((u<u')|trigger);
    width = max(.01,min(.99,p.lfoWidth(i)));
    triangle = select2(u<width,2*(u-width)/(1-width)-1,1-2*u/width);
    wave = ba.selectn(5,p.lfoShape(i),(sin(2*ma.PI*u),triangle,2*(u<width)-1,
                                        random,(random:si.smooth(ba.tau2pole(.2/p.lfoHz(i))))));
};

// The measured pitch curve repeats each octave. Interpolate from C to C
// with a cubic matching the slope and curvature at the lower endpoint.
tuned(note) = base*pow(2,floor(octave))*(1+x*(a+x*(b+x*(1-a-b)))) with {
    octave = note/12;
    x = ma.frac(octave);
    a = log(2);
    b = a*a/2;
    base = select2(ma.SR==48000,261.5374,261.4788);
};
// Analog starts a new oscillator on a millisecond grid offset 16 samples
// into each 512-frame Live block. The pitch settles with a short phase lag.
phaseOffset(wave,note,f) = ma.frac((frames+lag)*f/ma.SR) with {
    pos = ba.time%512;
    tick = int(ma.SR/1000);
    frames = pos-15-int(max(0,pos-16)/tick)*tick;
    k = note/12;
    lag = select2(wave==2,k*(-14.14 + k*(1.69-.049*k)),-13.5);
};
osc(i,key,t,trigger,mod) = p.oscillator(i)*(wave+p.sub(i)*sub) with {
    depth = p.OscillatorEnvAmount(i);
    sweep = ma.signum(depth)*.125*pow(576,abs(depth))*max(0,1-t/p.pitchTime(i));
    l = p.OscillatorLFOModPitch(i);
    note = (key-60)*p.keyTrack(i)+p.pitch(i)+sweep+48*l*abs(l)*mod;
    f = min(.47*ma.SR,tuned(note));
    offset = phaseOffset(p.wave(i),note,f);
    step = min(.47,f*p.multiplier(i)/ma.SR);
    master = os.hsp_phasor(1,f,trigger,offset);
    ramp = slave(p.multiplier(i));
    slave(1) = master;
    slave(multiple) = phase(f*multiple,trigger | (master<master'));
    saw(u) = 2*u-1-os.polyblep(step,u);
    width = clip(p.width(i)+p.OscillatorLFOModPW(i)*mod);
    duty = .037+.463*width;
    // The pulse has a width-dependent mean at each supported sample rate.
    bias = .56*width - select2(ma.SR==48000,.205,.008);
    pulse = .714*(saw(ramp)-saw(ma.frac(ramp+duty)))+bias;
    wave = shape(p.wave(i));
    shape(0) = sin(2*ma.PI*ramp);
    shape(1) = .714*saw(ma.frac(ramp+.5));
    shape(2) = pulse;
    shape(3) = 1.29*no.noise;
    subPhase = os.hsp_phasor(1,f/2,trigger,offset/2);
    sub = subTone(int(p.sub(i)>0),p.wave(i));
    subTone(0,w) = 0;
    subTone(1,0) = sin(2*ma.PI*subPhase);
    subTone(1,w) = .714*(2*(ma.frac(subPhase-.25*w)<.5)-1);
};

section(0,hz,q,x) = fi.svf.lp(hz,q,x);
section(1,hz,q,x) = fi.svf.bp(hz,q,x);
section(2,hz,q,x) = fi.svf.notch(hz,q,x);
section(3,hz,q,x) = fi.svf.hp(hz,q,x);
// Vowel resonances move together with cutoff. Morph their frequencies
// and relative strengths independently as the resonance knob moves.
vowel(v,a,b,c,d,e,f,g) = a+(b-a)*clip(v)+(c-b)*clip(v-1)+(d-c)*clip(v-2)
    +(e-d)*clip(v-3)+(f-e)*clip(v-4)+(g-f)*clip(v-5);
formants(cutoff,res,steep,x) = band(f1,g1)+band(f2,g2)+band(f3,g3) with {
    v = 6*clip(res);
    f1 = vowel(v,270,450,650,610,440,390,500);
    f2 = vowel(v,2300,1950,1730,960,1020,970,1340);
    f3 = vowel(v,3020,2550,2430,2450,2280,2300,1650);
    g1 = vowel(v,.72,1,1.42,1.5,1.15,.94,.86);
    g2 = vowel(v,.21,.28,.74,1,.54,.65,.6);
    g3 = vowel(v,.16,.18,.33,.10,.07,.06,.27);
    q = 15+15*steep;
    band(f,g) = g*sqrt(44100/(ma.PI*q*f))*fi.svf.bp(f*pow(4,clip(cutoff)-.5),q,x);
};
response(4,steep,cutoff,res,x) = formants(cutoff,res,steep,x);
response(mode,steep,cutoff,res,x) = x : seq(j,1+steep,section(mode,hz,quality)) with {
    hz = min(.495*ma.SR,30*pow(22000/30,clip(cutoff)));
    q = .1*pow(1200,clip(res));
    // A steep band-pass uses the full Q in each section.
    quality = select2(steep*(mode!=1),q,sqrt(q));
};
filterPath(i,cutoff,res,x) = filterSwitch(p.filterOn(i),i,cutoff,res,x);
filterSwitch(0,i,cutoff,res,x) = x;
filterSwitch(1,i,cutoff,res,x) =
    response(int(p.mode(i)/2),p.mode(i)%2,cutoff,res,x) : saturate(p.drive(i));
// The first three curves saturate symmetrically. The other three share
// the same negative knee, with less headroom on the positive half-cycle.
saturate(0) = _;
saturate(drive) = *(pow(2,((drive+2)%3)*.5)) : lookup(drive);
lookup(drive,x) = ba.tabulate(1,transfer(drive),8193,-64,64,x).lin;
transfer(drive,hot) = select2(hot<0,soft,0-soft) with {
    ceiling = ba.selectn(6,drive-1,(8,4,2,4,2,1.31));
    limit = select2((drive>=4)&(hot<0),ceiling,8)*sqrt(2);
    magnitude = abs(hot);
    space = limit-sqrt(2);
    t = max(0,magnitude-sqrt(2))/space;
    soft = min(magnitude,sqrt(2))+space*t*(1+.28*t)/(1+t*(.91+.28*t));
};

voice(f,v,g,prior,u) = par(i,2,stereo(i+1)) :> _,_ with {
    trigger = g>g';
    age = ((+(1)*(1-trigger)) ~ _) / ma.SR;
    start = ba.sAndH(trigger,prior);
    glide = select2(start>0,0,12*log(max(1,start)/max(1,f))/log(2)*exp(-10*age/max(.00001,p.glide)));
    random = ba.sAndH(trigger,no.noise);
    vib = sin(2*ma.PI*age*p.vibratoHz*(1+.1*p.vibratoError*random)) *
        p.vibrato*rise(age,p.vibratoDelay,p.vibratoFade);
    key = 69+12*log(max(1,f)/440)/log(2);
    tracking = (key+p.tune-60)/12;
    note = 69+(key-69)*p.tracking + p.tune + glide + vib +
           random*p.pitchError + ba.selectn(4,u,(0,1,-1,2))*p.spread;
    mod(i) = lfo(i,age,trigger);
    env(i) = envelope(i,g,v);
    source(i) = oscillator(int(p.oscillator(i)>0),i);
    oscillator(0,i) = 0;
    oscillator(1,i) = osc(i,note,age,trigger,mod(i));
    noise = 1.43*p.noiseLevel*fi.lowpass(1,p.noiseColor,no.noise);
    balance(i,x) = select2(i==1,sin(angle(1-x)),sin(angle(x)));
    send(1,1,j) = 0;
    send(2,0,j) = 0;
    send(i,b,j) = source(j)*balance(i,b);
    input(i) = send(i,p.balance(1),1)+send(i,p.balance(2),2)
               + noise*balance(i,p.noiseBalance);
    cutoff(i) = p.cutoff(i)+4*log(2)/log(22000/30)*(
        tracking*bipolar(p.FilterKbdCutoffMod(i)) + mod(i)*bipolar(p.FilterLFOCutoffMod(i))
        + 4*env(i)*bipolar(bipolar(p.FilterEnvCutoffMod(i))));
    res(i) = p.resonance(i)+4*log(2)/log(1200)*(
        tracking*bipolar(p.FilterKbdQMod(i)) + mod(i)*bipolar(p.FilterLFOQMod(i))
        + env(i)*bipolar(p.FilterEnvQMod(i)));
    first = filterPath(1,cutoff(1),res(1),input(1));
    second = filterPath(2,cutoff(2)+p.linked*(cutoff(1)-.5),res(2),feed(p.serial));
    feed(0) = input(2);
    feed(send) = input(2)+first*(2*send*send);
    path(1) = first;
    path(2) = second;
    amp(i) = ampSwitch(int(p.amplifier(i)>0),i);
    ampSwitch(0,i) = 0;
    ampSwitch(1,i) = path(i)*p.amplifier(i)*env(i+2)*
             exp(tracking*p.AmplifierKbdAmpMod(i))*(1+mod(i)*p.AmplifierLFOAmpMod(i));
    pan(i) = angle(p.pan(i)+.5*(tracking*p.AmplifierKbdPanMod(i)
             +mod(i)*p.AmplifierLFOPanMod(i)+env(i+2)*p.AmplifierEnvPanMod(i)));
    stereo(i) = amp(i)*sin(ma.PI/2-pan(i)), amp(i)*sin(pan(i));
};
synth(f,v,g,prior) = par(u,p.unison,voice(f,v,g,prior,u):par(ch,2,
    de.delay(16384,int(p.delay*u*ma.SR)))) :> _,_ : *(level),*(level)
with { level = p.level*sqrt(2); };
