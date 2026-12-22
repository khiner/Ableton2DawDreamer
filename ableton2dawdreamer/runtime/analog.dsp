import("keyboard.lib");
angle(x) = unit(x)*ma.PI/2;

// A finite exponential segment reaches its target precisely at the deadline.
segment(t,exponential) = select2(exponential,unit(t),
    (1-exp(-3.5*unit(t)))/(1-exp(-3.5)));
envelope(i,gateSignal,v) = level * ba.db2linear(24.08*p.velocity(i)*velocity) with {
    g = gateSignal>0;
    reset = (g>g') | ((gateSignal>1) & (1-p.legato(i)));
    velocity = (127*v-64)/63;
    a = p.attack(i)*ratio(-48*velocity*p.attackVelocity(i));
    d = p.decay(i);
    r = p.release(i);
    s = p.sustain(i);
    shape(t) = segment(t,p.exponential(i));
    held = elapsed(reset);
    loop = p.loop(i);
    period = a+d+(loop==2)*r;
    cycle = held-period*floor(held/period);
    age = select2((loop==1)|(loop==2),held,cycle);
    attack = shape(age/a);
    decay = 1-(1-s)*shape((age-a)/d);
    hold = p.sustainTime(i);
    fade(time) = s*(1-shape((age-a-d)/time));
    sustain = select2(loop==2,select2(hold>0,s,fade(max(.0001,hold))),fade(r));
    repeatStart = (loop==1)*(held>period)*s;
    peak = repeatStart+(1-repeatStart)*attack;
    target = select2(age<a,select2(age<a+d,sustain,decay),peak);
    down = select2(p.freeRun(i),g,(held<a+d) & ((max(reset) ~ _)>0));
    offTime = elapsed(down);
    last = ba.sAndH(down<down',target');
    level = select2(down,last*(1-shape(offTime/r)),target);
};

phase(f,reset) = os.hsp_phasor(1,min(.47*ma.SR,f),reset,0);
lfoSwitch(0,i,t,trigger) = 0;
lfoSwitch(1,i,t,trigger) = rise(t,p.lfoDelay(i),p.lfoFade(i))*wave with {
    u = ma.frac(phase(p.lfoHz(i),trigger*p.lfoReset(i))+p.phase(i));
    random = no.noise : ba.sAndH((u<u')|trigger);
    width = max(.01,min(.99,p.lfoWidth(i)));
    triangle = select2(u<width,2*(u-width)/(1-width)-1,1-2*u/width);
    wave = ba.selectn(5,p.lfoShape(i),(sin(2*ma.PI*u),triangle,2*(u<width)-1,
                                        random,(random:si.smooth(ba.tau2pole(.2/p.lfoHz(i))))));
};

// Convert middle C to a period using the same octave curve as the keyboard.
referencePeriod = octaveRatio(ma.log2(ma.SR)-ma.log2(midiC));
tuned(note) = ma.SR/referencePeriod*octaveRatio(note/12);

// The pitch clock pauses with the voice.
pitchFrames = 41;
pitchBlend(trigger,reset,running,age) = unit((age*ma.SR-wait)/(pitchFrames-1)) with {
    wait = ba.sAndH(trigger,select2(reset,(tick ~ _)',0));
    tick(prev) = select2(reset,(prev+pitchFrames-running)%pitchFrames,pitchFrames-1);
};

// The pulse oscillator times the two edges separately. A shorter period
// can move an edge into the past, so carry at most one frame across it.
pulsePhase(period,duty,reset,running) = (advance ~ (_, _)) : position with {
    advance(high,age) = select2(reset,high!=edge,0),select2(reset,next,0) with {
        elapsed = age + running;
        excess = elapsed - period*select2(high,1-duty,duty);
        edge = (excess >= 0) & running;
        next = select2(edge,elapsed,min(1,excess));
    };
    position(high,age) = ma.frac(high*(1-duty)+(age+.5-edgeFrames)/period);
};

// Saw and pulse share the integrated tail of a Hann-windowed sinc.
edgeFrames = 13;
blep(t) = ba.tabulate(1,correction,4097,0,edgeFrames,min(t,edgeFrames)).lin;
correction(t) = sum(i,edgeFrames,kernel(t+i+.5));
kernel(t) = sin(ma.PI*t)/(ma.PI*t)*(.5+.5*cos(ma.PI*min(t,radius)/radius))
with { radius = edgeFrames+.5; };

osc(i,key,t,trigger,reset,mod,running,blend) = p.oscillator(i)*(wave+p.sub(i)*sub) with {
    depth = p.OscillatorEnvAmount(i);
    sweep = ma.signum(depth)*.125*pow(576,abs(depth))*max(0,1-t/p.pitchTime(i));
    l = p.OscillatorLFOModPitch(i);
    note = (key-60)*p.keyTrack(i)+p.pitch(i)+p.midiPressure*p.ChannelPressureTarget(i)+sweep+48*bipolar(l)*mod;
    target = min(.47*ma.SR,tuned(note));
    // Interpolate intervals in seconds. The pulse timer starts at 20% duty
    // and ramps its high time independently of the full period.
    interval(fraction,initial) = (1-blend)*previous + blend*duration with {
        duration = fraction/target;
        previous = ba.sAndH(trigger,select2(reset,duration',initial/tuned(0)));
    };
    f = select2(blend==1,1/max(interval(1,1),1.0/ma.SR),target);
    step = min(.47,f*p.multiplier(i)/ma.SR);
    clockHz = f*running;
    master = os.hsp_phasor(1,clockHz,reset,f/ma.SR);
    ramp = slave(p.multiplier(i));
    slave(1) = select2(p.wave(i)==2,master,pulsePhase(ma.SR/f,duty,reset,running));
    slave(multiple) = phase(clockHz*multiple,reset | (master<master'));
    saw(u) = 2*(u+blep(u/step)-blep((1-u)/step))-1;
    width = unit(p.width(i)+p.OscillatorLFOModPW(i)*mod);
    // Minimum two samples high, up to half the cycle.
    fraction = min(.5,max(2*target/ma.SR,.0365+.4635*knob(width)));
    duty = select2(blend==1,interval(fraction,.2)*f,fraction);
    // Both waveforms reject DC while running and hold their state at rest.
    ac(x,rate,start) = .718*(x-(follow ~ _)) with {
        follow(prev) = select2(reset,prev+running*rate*(x-prev),start);
    };
    wave = shape(p.wave(i));
    shape(0) = sin(2*ma.PI*ramp);
    shape(1) = ac(saw(ma.frac(ramp+.5-.5*step)),.0005,0);
    shape(2) = ac(pulse,.000005,initial) with {
        pulse = 2*duty+saw(ramp)-saw(ma.frac(ramp+duty));
        // Initial DC level measured at 44.1 and 48 kHz.
        initial = select2(ma.SR==48000,.4096,.0852);
    };
    shape(3) = 1.29*no.noise;
    subPhase = os.hsp_phasor(1,clockHz/2,reset,f/ma.SR/2);
    sub = subTone(int(p.sub(i)>0),p.wave(i));
    subTone(0,w) = 0;
    subTone(1,0) = sin(2*ma.PI*subPhase);
    subTone(1,w) = .714*(2*(ma.frac(subPhase-.25*w)<.5)-1);
};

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

layer(f,v,g,prior,u) = par(i,2,stereo(i+1)) :> _,_ with {
    trigger = g>g';
    // A retrigger pulse during release preserves the running oscillators.
    // A legato pulse while the key is down still resets their phase.
    resetPhase = trigger & ((g==1) | (g'>0));
    age = elapsed(trigger);
    start = ba.sAndH(trigger,prior);
    glide = (start>0)*semitonesFromStart*exp(-10*age/max(.00001,p.glide));
    semitonesFromStart = 12*log(max(1,start)/max(1,f))/log(2);
    random = ba.sAndH(trigger,no.noise);
    vib = sin(2*ma.PI*age*p.vibratoHz*vibratoError(random)) *
        (p.vibrato + p.midiWheel*p.ModWheelTarget)*rise(age,p.vibratoDelay,p.vibratoFade);
    key = 69+semitones(f);
    tracking = (key+p.tune-60)/12;
    note = 69+(key-69)*p.tracking + p.tune + glide + vib + p.bend +
           random*p.pitchError + ba.selectn(4,u,(0,1,-1,2))*p.spread;
    mod(i) = lfoSwitch(p.lfo(i),i,age,trigger);
    env(i) = envelope(i,g,v);
    source(i) = oscillator(p.oscillatorEnabled(i),i);
    oscillator(0,i) = 0;
    // Oscillators coast for 100 ms beyond the last amplifier release tick.
    releaseTicks = 1 + int(max(p.release(3),p.release(4))*ma.SR/tickFrames);
    running = p.freeRun(3) | p.freeRun(4) | (elapsed(g>0) <= (100+releaseTicks)*tickFrames/ma.SR);
    blend = pitchBlend(trigger,resetPhase,running,age);
    oscillator(1,i) = osc(i,note,age,trigger,resetPhase,mod(i),running,blend);
    noise = 1.43*p.noiseLevel*fi.lowpass(1,p.noiseColor,no.noise);
    balance(i,x) = select2(i==1,sin(angle(1-x)),sin(angle(x)));
    send(1,1,j) = 0;
    send(2,0,j) = 0;
    send(i,b,j) = source(j)*balance(i,b);
    input(i) = send(i,p.balance(1),1)+send(i,p.balance(2),2)
               + noise*balance(i,p.noiseBalance);
    cutoff(i) = modCutoff(p.cutoff(i),tracking,p.FilterKbdCutoffMod(i),
        mod(i),p.FilterLFOCutoffMod(i),env(i),p.FilterEnvCutoffMod(i));
    res(i) = modResonance(p.resonance(i),tracking,p.FilterKbdQMod(i),
        mod(i),p.FilterLFOQMod(i),env(i),p.FilterEnvQMod(i));
    filter(0,i,c,x) = x;
    filter(1,i,c,x) = voiceFilter(p.mode(i),30,.49*ma.SR,c,res(i),x) : saturate(p.drive(i));
    path(1) = filter(p.filterOn(1),1,cutoff(1),input(1));
    path(2) = filter(p.filterOn(2),2,cutoff(2)+p.linked*(cutoff(1)-.5),feed(p.serial));
    feed(0) = input(2);
    feed(send) = input(2)+path(1)*(2*send*send);
    amp(i) = ampSwitch(p.amplifierEnabled(i),i);
    ampSwitch(0,i) = 0;
    ampSwitch(1,i) = path(i)*p.amplifier(i)*env(i+2)*
             exp(tracking*p.AmplifierKbdAmpMod(i))*(1+mod(i)*p.AmplifierLFOAmpMod(i));
    pan(i) = angle(p.pan(i)+.5*(tracking*p.AmplifierKbdPanMod(i)
             +mod(i)*p.AmplifierLFOPanMod(i)+env(i+2)*p.AmplifierEnvPanMod(i)));
    stereo(i) = amp(i)*sin(ma.PI/2-pan(i)), amp(i)*sin(pan(i));
};
voiceGlide(f,v,g,prior) = par(u,p.unison,layer(f,v,g,prior,u):par(ch,2,unisonDelay(u))) :> _,_ : *(level),*(level)
with { level = p.level*sqrt(2); };

voice(f,v,g) = voiceGlide(f,v,g,0);
