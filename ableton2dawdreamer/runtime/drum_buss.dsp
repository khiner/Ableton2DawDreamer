import("stdfaust.lib");
bypass = library("effect_bypass.lib");

active = nentry("active",1,0,1,1);
comp = checkbox("comp");
drive = hslider("drive",.2,0,1,.0001);
driveType = nentry("drive_type",0,0,2,1);
crunch = hslider("crunch",0,0,1,.0001);
damp = hslider("damp_hz",9200,500,20000,.001);
transients = hslider("transients",0,-1,1,.0001);
boom = hslider("boom",0,0,1,.0001);
boomHz = hslider("boom_hz",50,30,90,.001);
decay = hslider("decay",1,0,1,.0001);
audition = checkbox("audition");
trim = hslider("trim",1,.00031622,1,.000001);
makeup = hslider("gain",1,.00999999,1.412538,.000001);
wet = hslider("wet",1,0,1,.0001);

butter = 1/sqrt(2);
allpass(hz) = fi.svf.ap(hz,butter);
lowpass(hz) = fi.svf.lp(hz,butter) : fi.svf.lp(hz,butter);
dry = allpass(116) : allpass(8140);
clip(x) = max(-1,min(1,x));

// In Medium and Hard modes with Comp engaged the drive feeds the detector.
preGain = ba.if(comp,ba.db2linear(ba.selectn(3,driveType,(0,18*drive,6.2*exp(drive)))),1);
compressor(l,r) = gain(left),gain(right) with {
    follower = an.amp_follower_ar(.0012,.35);
    left = follower(l*preGain);
    right = follower(r*preGain);
    peak = max(left,right);
    gain(local) = ba.if(comp,preGain*ba.db2linear(11.1-(2.0/3)*max(0,level+20.25)),1) with {
        level = ba.linear2db(max(1e-12,.08*peak+.92*local));
    };
};

distort(x) = ba.selectn(3,driveType,(soft,medium,hard)) with {
    // Soft blends the fundamental with the third Chebyshev harmonic.
    u = clip(x);
    soft = ((1-drive)*u + drive*drive*u*(3-4*u*u))*pow(4/3,4*min(drive,1-drive));
    medium = ba.if(comp,hardClip(x),clip(x*ba.db2linear(15*drive)));
    hard = hardClip(ba.if(comp,x,x*ba.db2linear(2.73*exp(1.5*drive))));
    hardClip(z) = v*(1-4*v*v/27) with { v = 1.5*clip(z/1.5); };
};

color = fi.highpass(1,30.5)
    : fi.svf.bell(173,.809,1.39)
    : fi.svf.bell(721,.601,-3.322)
    : fi.svf.bell(5327,.296,1.526)
    : fi.svf.hs(8248,.674,-2.484)
    : *(ba.db2linear(4.333));

damping = si.smooth(pole) with {
    normalized = damp/ma.SR;
    pole = exp(-2*ma.PI*normalized*(1+.25*normalized*normalized+4.55*pow(normalized,4)));
};

// Compare envelopes in a compressed amplitude domain. The long peak
// memory makes a quiet hit following a loud one different from an isolated hit.
envelope(x,a,r) = pow(si.onePoleSwitching(a,r,abs(x))+.00001,1/6);
sustain(x) = max(0,envelope(x,.00067,3.01)-envelope(x,.00066,.0425));
shape(x) = ba.db2linear(abs(transients)*change) with {
    peak = pow(si.onePoleSwitching(.000018,.028,x)+.00001,.137);
    average = pow(si.onePoleSwitching(.028,.038,x)+.00001,.137);
    edge = max(0,peak-1.20*average);
    rise = min(15.25,87*si.onePoleSwitching(.000086,.016,edge));
    fall = sustain(x);
    change = ba.if(transients>0,rise+36.6*fall,.64*rise-50*fall);
};

// Rotate a damped two-state resonator, so changing pitch cannot make its poles unstable.
resonate(x) = (step ~ (_,_))(x) : phase with {
    q = 1/(1/67+2.18*pow(1-boom,4.09));
    radius = exp(0-ma.PI*boomHz/(ma.SR*q));
    angle = 2*ma.PI*boomHz/ma.SR;
    c = radius*cos(angle);
    s = radius*sin(angle);
    // Low tunings couple more strongly to the resonator as Boom increases.
    excitation = .947*pow(boom,.203)*(1+.14*boom*tilt*tilt);
    step(real,imag,input) = c*real-s*imag+angle*input*excitation, s*real+c*imag;
    phase(real,imag) = (tilt*real-imag)/sqrt(1+tilt*tilt);
    tilt = pow(30.28/boomHz,1.318);
};

// Feed excess bass energy back through a leaky integrator. This limits
// the excitation of Boom while allowing quiet notes to ring freely.
bass(low) = (body ~ integrate) : max(-1.26) : min(1.26) with {
    body(memory) = (1-.149*boom)*low + resonate(low-memory) - memory;
    integrate(v) = (v-max(-1.23,min(1.23,v)))*amount : + ~ *(leak);
    amount = 1-exp(-2*ma.PI*2850/ma.SR);
    leak = exp(-2*ma.PI*30.5/ma.SR);
};

bands(x) = low,mid+high,crunchMid+high with {
    lowSplit = lowpass(103.8,x);
    rest = allpass(103.8,x)-lowSplit;
    bottom = allpass(8556,lowSplit);
    low = bottom * ba.if((driveType==2) & (comp==0),ba.db2linear(3.5*exp(1.5*drive)),1);
    mid = lowpass(8556,rest);
    high = allpass(8556,rest)-mid;
    crunchMid = mid+(.6*crunch+.27*crunch*crunch)*sin(max(0-ma.PI/2,min(ma.PI/2,3.07*mid)));
};

process(l,r) = channel(l,left),channel(r,right) with {
    gains = compressor(trim*l,trim*r);
    split(x,gain) = trim*x*gain : distort : color : bands;
    left = split(l,(gains : _,!));
    right = split(r,(gains : !,_));

    // Each band shares its envelope across the stereo pair.
    bottom(b) = b : _,!,!;
    upper(b) = b : !,_,!;
    detector = max(abs(bottom(left)),abs(bottom(right)));
    reduction = max(0,envelope(detector,.00065,2.8)-envelope(detector,.00007,.048));
    lowGain = ba.db2linear(-110*(1-decay)*reduction);
    highGain = shape(.5*(abs(upper(left))+abs(upper(right))));
    channel(x,b) = (1-on)*x+on*result with {
        on = bypass.wetMix(active,0);
        low = lowGain*bass(bottom(b));
        high = highGain*(b : !,!,_);
        limited = damping : max(0-ma.PI/2) : min(ma.PI/2) : sin;
        result = ba.if(audition,makeup*limited(low),(1-wet)*dry(x)+wet*makeup*limited(low+high));
    };
};
