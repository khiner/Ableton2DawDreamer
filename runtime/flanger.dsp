import("stdfaust.lib");
mode = nentry("mode",1,0,2,1);
seconds = nentry("seconds",0.0025,0.001,0.25,0.000001);
amount = nentry("amount",0.35,0,1,0.000001);
rate = nentry("rate",1,0.001,200,0.000001);
rate2 = nentry("rate2",1,0.001,200,0.000001);
sync1 = checkbox("sync");
sync2 = checkbox("sync2");
spinMode = checkbox("spin_enabled");
phase = nentry("phase",90,0,360,0.001)/360;
spin = nentry("spin",0,-1,1,0.0001);
blend = nentry("lfo_blend",0,0,1,0.0001);
modRoute = nentry("mod_blend",0,0,1,0.0001);
envAmt = nentry("env_amount",0,-1,1,0.0001);
attack = nentry("env_attack",0.001,0,10,0.000001);
release = nentry("env_release",0.12,0,10,0.000001);
safeBass = nentry("safe_bass",5,4.99999,3000,0.00001);
feedback = nentry("feedback",0,-0.99,0.99,0.00001);
warmth = nentry("warmth",0,0,1,0.0001);
invert = checkbox("invert");
cutoff = nentry("cutoff",400,20,20000,0.01);
notches = nentry("notch_count",2,0,42,1);
spread = nentry("spread",0,0,2,0.0001);
wet = nentry("wet",0.5,0,1,0.000001);
level = nentry("level",1,0,2,0.000001);

frame(time) = time % int(ma.SR);
cycle(time,hz) = ma.frac(((time-frame(time))/ma.SR)*hz) + frame(time)*hz/ma.SR;
delay(lag,x) = it.interpolate_cubic(ma.frac(lag),read(-1),read(0),read(1),read(2))
with { read(offset) = de.delay(65536,int(lag)+offset,x); };
color(x,dry) = x + warmth*(colored-x) with {
    filtered = x : fi.lowpass(2,6758);
    low = dry : fi.lowpass(1,safeBass);
    ac = filtered-low;
    bias = ma.PI/20;
    driven = .25*(sin(min(ma.PI/2,max(-1 * ma.PI / 2,2*ma.PI*ac+bias)))-sin(bias));
    colored = low+(driven : fi.highpass(1,5));
};
channel(x,right,time) = x*(1-wet) + level*wet*color(x+0.5*band,x) with {
    env = 2*(x : an.amp_follower_ar(min(.03,attack),release));
    offset = right*phase*(1-spinMode);
    angle(hz,synced) = cycle(select2(synced,time,ba.time),hz*(1+right*spin))+offset;
    lfo1 = sin(2*ma.PI*angle(rate,sync1));
    lfo2 = 1-4*abs(ma.frac(angle(rate2,sync2)+0.25)-0.5);
    mod = (1-blend)*lfo1 + blend*lfo2;
    sweep = min(1,max(0,amount*(1+mod)/2 + env*envAmt));
    flange = seconds*pow(2,-6*sweep);
    motion = amount*mod+env*envAmt;
    exponent = 0.5*(motion : si.smooth(ba.tau2pole(1/(2*ma.PI*30))));
    // The measured delay ratio changes on a 2^-17 octave grid.
    octave = round(exponent*131072)/131072;
    u = min(1,abs(octave)/.175);
    // Sub-5-ppm deviation from exp2 on the measured +/-0.175-octave sweep.
    correction = u*select2(octave<0,-12.39+u*(21.60-7.66*u),19.81+u*(-30.14+12.22*u));
    doubler = seconds*(pow(2,octave)+1e-6*correction);
    lag = 1 + ma.SR*max(0.00001,select2(mode==2,flange,doubler));
    center = min(0.45*ma.SR,max(1,cutoff*pow(2,4*(1-modRoute)*motion)));
    q = pow(2,1-4*min(spread,.5))*pow(.2,max(0,2*spread-1))*pow(2,4*modRoute*amount*mod);
    // Split each all-pass into its direct gain and delayed state so that
    // the feedback path can be solved without adding a sample of latency.
    pole = sin(2*ma.PI*center/ma.SR)/(2*q);
    g = (1-pole)/(1+pole);
    a1 = -2*cos(2*ma.PI*center/ma.SR)/(1+pole);
    count = max(1,notches);
    stage(i,v,residual) = select2(i<count,v,y),select2(i<count,residual,g*residual+next) with {
        y = v : fi.tf2(g,a1,1,a1,g);
        next = a1*(v-y)+v'-g*y';
    };
    chain(v) = (v,0) : seq(i,42,stage(i));
    direct = pow(g,count);
    // The first output carries only the delayed state back around the loop.
    solve = (+ : /(1-feedback*direct) : chain : ro.cross(2)) ~ *(feedback);
    phaser = x : solve : !,_;
    // The feedback operator contributes one frame to the delay line.
    delayed = x : (+) ~ (delay(max(0,lag-1)) : *(feedback)) : delay(lag);
    tap = (1+feedback)*select2(mode==0,delayed,phaser);
    band = ((1-2*invert)*tap-x) : fi.highpass(1,safeBass);
};
process(l,r) = channel(l,0,time),channel(r,1,time) with {
    amplitude = max(abs(l),abs(r));
    awake = ba.countdown(int(0.30145*ma.SR), amplitude>1e-9)>0;
    time = awake : (+) ~ _ : mem;
};
