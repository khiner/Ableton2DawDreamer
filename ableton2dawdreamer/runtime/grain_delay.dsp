import("stdfaust.lib");
bypass = library("effect_bypass.lib");
active = nentry("active",1,0,1,1);
spray = hslider("spray_ms",0,0,500,.001)*.001;
freq = hslider("frequency_hz",10,1,150,.001);
pitch = hslider("pitch",0,-36,12,.001);
scatter = hslider("random_pitch",0,0,161.2,.001);
feedback = hslider("feedback",0,0,.95,.00001);
wet = hslider("wet",1,0,1,.00001);
mix = .5*(1-cos(ma.PI*wet))*bypass.wetMix(active,0);
division = ba.selectn(8,nentry("division",0,0,7,1),(1,2,3,4,5,6,8,16));
beats = division*.25*(1+hslider("offset",0,-.3331,.3331,.000001));
duration = ba.if(checkbox("sync"),beats*hslider("beat_seconds",.5,.01,10,.000001),
                 .001*hslider("milliseconds",80,1,128,.001));

// Each head traverses one Hann window. Interleave the two channels by a
// quarter period and pick a new displacement and pitch at each grain start.
// A new head starts on each wrap of the quarter-grain clock.
waiting = checkbox("clock_reset");
quarter = 4*freq/ma.SR*(1-waiting) : (+ : ma.frac) ~ _;
sector = (quarter<quarter') : (+ : %(4)) ~ _;
clock = .25*(sector+quarter);
capacity = 1048576;
grain(i,x) = weight * de.fdelay(capacity,frames,x) with {
    phase = ma.frac(clock+.25*i);
    restart = (phase<phase') | (ba.time==0) | (waiting<waiting');
    noise(seed) = no.noise_env(seed+i).noise;
    ratio = pow(2,pitch/12)+scatter*.001*noise(11);
    // A moving control changes the next grain, never a head already reading.
    latch = ba.sAndH(restart);
    shift = (phase-.5)*latch((1-ratio)/freq);
    jitter = latch(spray*.5*(1+noise(31)));
    frames = min(capacity,max(0,(latch(duration)+shift+jitter)*ma.SR));
    weight = .5-.5*cos(2*ma.PI*phase);
};
head(c,x) = grain(c,x)+grain(c+2,x);
cycle(previous,l,r) = right,left,right with {
    left = head(0,l+feedback*previous);
    right = head(1,r+feedback*left);
};
blend(x,y) = x+mix*(y-x);
process(l,r) = (l,r) : (cycle ~ _) : !,blend(l),blend(r);
