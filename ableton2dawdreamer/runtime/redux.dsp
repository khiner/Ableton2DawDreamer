import("stdfaust.lib");
bits = nentry("bits",16,1,16,1);
hz = hslider("hz",40000,20,40000,0.001);
mix = hslider("mix",1,0,1,0.0001);

shape = hslider("shape",0,0,1,0.0001);
jitter = hslider("jitter",0,0,1,0.0001);
shift = checkbox("shift");
eco = checkbox("eco");
pre = checkbox("pre");
post = checkbox("post");
octaves = hslider("post_offset",-2,-5,5,0.0001);
steps = pow(2,bits-1);
uniform(x) = min(steps-1,max(-steps,ma.signum(x)*floor(abs(x)*steps+0.5)))/steps;

// Live interpolates the A-law compression parameter in log space.
A = pow(87.6,shape);
scale = 1+log(A);
compress(x) = ma.signum(x)*select2(A*abs(x)<1,1+log(max(1,A*abs(x))),A*abs(x))/scale;
expand(x) = ma.signum(x)*select2(scale*abs(x)<1,exp(scale*abs(x)-1),scale*abs(x))/A;
codeOffset = 0.5*shift/steps;
quant(x) = expand(uniform(compress(x)-codeOffset)+codeOffset);
silentCode = quant(0)*(1-post);
// The observed acquisition clock has its origin 30 input samples before
// processor start. Output steps cross their midpoints one sample before the
// acquisition instant. Integrate each held step over one output sample.
increment = hz/ma.SR;
base = (+(increment) : ma.frac) ~ _;
phase = ma.frac(base + 30.5*increment);
// Jitter displaces one acquisition within each discrete clock period.
// A displaced time that crosses the period boundary wraps to its other end.
window = ma.frac(base + 3 - 2.02*increment);
cycle = window < window';
position = (+(1) : *(1-cycle)) ~ _;
period = 1/increment;
startPhase = window/increment : ba.sAndH(cycle);
lastFrame = max(0,floor(period+1-startPhase)-1);
displacement(ch) = 0.25*jitter*(no.noise_env(7389+ch).noise+no.noise_env(4091+ch).noise);

reduce(ch,x) = select2(tick*(int(eco)==0),held,held' + age*(held-held'))
with {
    acquisition = period*ma.frac(1+(-0.05-startPhase)*increment+
                                 (displacement(ch) : ba.sAndH(cycle)))-0.46;
    event = min(lastFrame,max(0,floor(acquisition+0.5)));
    tick = select2(jitter>0,phase<phase',position==event);
    age = min(1,select2(jitter>0,phase/increment,max(0,event-acquisition+0.5)));
    // Estimate the continuous input at the acquisition instant. Extrapolate
    // only across a continuing slope to avoid amplifying an isolated edge.
    slope = x-x';
    tangent = select2(slope*slope' > 0,0,ma.signum(slope)*min(abs(slope),abs(slope')));
    held = ba.sAndH(tick,quant(x+(1-eco)*(1.5-age)*tangent)-silentCode);
};
oneBitTrim = select2(bits==1,1,ba.db2linear(-6));
// Sixteen Butterworth poles give the measured pre/post anti-imaging slope.
butter = library("butterworth.lib");
lowpass(fc) = butter.cascade(fi.svf.lp,16,min(0.48*ma.SR,fc),1);
channel(ch,x) = (1-mix)*x + mix*wet with {
    filtered = select2(pre,x,lowpass(hz/2,x));
    reduced = reduce(ch,filtered)*oneBitTrim;
    coupled = select2(post,reduced,lowpass(hz*0.5*pow(2,octaves),reduced)) : fi.highpass(1,5);
    wet = coupled + oneBitTrim*silentCode*exp(-2*ma.PI*5*(ba.time+31)/ma.SR);
};
process = channel(0),channel(1);
