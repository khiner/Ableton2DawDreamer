import("stdfaust.lib");
bypass = library("effect_bypass.lib");
active = nentry("active",1,0,1,1);
spray = hslider("spray_ms",0,0,500,.001)*.001;
freq = hslider("frequency_hz",10,1,150,.001);
pitch = hslider("pitch",0,-36,12,.001);
scatter = hslider("random_pitch",0,0,161.2,.001);
feedback = hslider("feedback",0,0,.95,.00001);
mix = hslider("wet",1,0,1,.00001)*bypass.wetMix(active,0);
division = ba.selectn(8,nentry("division",0,0,7,1),(1,2,3,4,5,6,8,16));
beats = division*.25*(1+hslider("offset",0,-.3331,.3331,.000001));
duration = ba.if(checkbox("sync"),beats*hslider("beat_seconds",.5,.01,10,.000001),
                 .001*hslider("milliseconds",80,1,128,.001));

// Each head traverses one Hann window. Interleave the two channels by a
// quarter period and pick a new displacement and pitch at each grain start.
// Accumulate signed phase in sample pairs. The rounding of this clock
// affects where the heads align even a few seconds into a note.
step = 2*freq/ma.SR;
waiting = checkbox("clock_reset");
elapsed = ba.time-((ba.time+1) : ba.sAndH(waiting));
even = (elapsed%2)==0;
pair = next ~ _ with {
    next(last) = phase-(phase>=.5) with { phase = last+step*even*(1-waiting); };
};
clock = pair - even*.5*step;
grain(channel,i,x) = weight * de.fdelay(1048576,frames,x) with {
    phase = ma.frac(clock+.5*i+.25*channel);
    restart = (phase<phase') | (elapsed==0);
    held(seed) = no.noise_env(seed).noise : ba.sAndH(restart);
    ratio = pow(2,pitch/12)+scatter*.001*held(11+channel+2*i);
    shift = (phase-.5)*(1-ratio)/freq;
    frames = min(1048576,max(0,(duration+shift+spray*.5*(1+held(31+channel+2*i)))*ma.SR));
    weight = .5-.5*cos(2*ma.PI*phase);
};
head(c,x) = grain(c,0,x)+grain(c,1,x);
cycle(previous,l,r) = right,left,right with {
    left = head(0,l+feedback*previous);
    right = head(1,r+feedback*left);
};
blend(x,y) = x+mix*(y-x);
process(l,r) = (l,r) : (cycle ~ _) : !,blend(l),blend(r);
