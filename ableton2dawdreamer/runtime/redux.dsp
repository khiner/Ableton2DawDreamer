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

radius = 30;
// Eco skips both sinc kernels. Match the control delays to the audio path.
align(frames,x) = select2(eco,x@frames,x);
atCapture(x) = ba.if(ba.time<radius-1,x,align(radius-1,x));
atOutput = align(2*radius);
steps = pow(2,atCapture(bits)-1);
uniform(x) = min(steps-1,max(-steps,ma.signum(x)*floor(abs(x)*steps+0.5)))/steps;

// Live interpolates the A-law compression parameter in log space.
A = pow(87.6,atCapture(shape));
scale = 1+log(A);
compress(x) = ma.signum(x)*select2(A*abs(x)<1,1+log(max(1,A*abs(x))),A*abs(x))/scale;
expand(x) = ma.signum(x)*select2(scale*abs(x)<1,exp(scale*abs(x)-1),scale*abs(x))/A;
codeOffset = 0.5*atCapture(shift)/steps;
quant(x) = expand(uniform(compress(x)-codeOffset)+codeOffset);
silentCode = quant(0)*(1-atCapture(post));

// Accumulating in Hz keeps integral rates exact. Eco uses a fractional
// clock on the host grid and the sinc path acquires at the kernel center.
increment = hz/ma.SR;
wrap(x) = x-ma.SR*(x>=ma.SR);
clock = select2(eco,((+(hz) : wrap) ~ _)/ma.SR,(+(increment) : ma.frac) ~ _);
phase = select2(eco,clock,ma.frac(clock + (radius+0.5)*increment));
// Jitter displaces one acquisition within each discrete clock period.
// A displaced time that crosses the period boundary wraps to its other end.
window = ma.frac(clock + 3 - 2.02*increment);
cycle = window < window';
position = (+(1) : *(1-cycle)) ~ _;
period = 1/increment;
startPhase = window/increment : ba.sAndH(cycle);
lastFrame = max(0,floor(period+1-startPhase)-1);
displacement(ch) = 0.25*jitter*(no.noise_env(7389+ch).noise+no.noise_env(4091+ch).noise);

// A held sample is a sum of steps. Integrate a windowed sinc once to
// tabulate a band-limited step, then add only the correction at each edge.
resolution = 1024;
kernel(t) = sinc*(0.42+0.5*cos(angle)+0.08*cos(2*angle)) with {
    z = ma.PI*t;
    angle = z/radius;
    sinc = select2(t==0,sin(z)/(z+(t==0)),1);
};
lookup(data,index) = rdtable(2*radius*resolution+1,data,index);
impulse = kernel(ba.time/resolution-radius);
response = (+(kernel((ba.time-0.5)/resolution-radius)/resolution) ~ _);
capture(x,p) = sum(i,2*radius,(x@i)*lookup(impulse,(i+1)*resolution-p));
reconstruct(held,p) = held@radius + sum(i,2*radius,correction(i)@i) with {
    // The step midpoint precedes acquisition by one frame.
    correction(i) = (held-held')*(lookup(response,i*resolution+p)-(i>=radius));
};

reduce(ch,x) = select2(eco,reconstruct(held,p),held)
with {
    acquisition = period*ma.frac(1+(-0.05-startPhase)*increment+
                                 (displacement(ch) : ba.sAndH(cycle)))-0.46;
    event = min(lastFrame,max(0,floor(acquisition+0.5)));
    tick = select2(jitter>0,phase<phase',position==event);
    age = min(1,select2(jitter>0,phase/increment,max(0,event-acquisition+0.5)));
    p = int(floor(age*resolution+0.5));
    sample = select2(eco,capture(x,p),x);
    held = sample : quant : -(silentCode) : ba.sAndH(tick);
};
oneBitTrim = select2(bits==1,1,ba.db2linear(-6));
// Sixteen Butterworth poles give the measured pre/post anti-imaging slope.
butter = library("butterworth.lib");
lowpass(fc) = butter.cascade(fi.svf.lp,16,min(0.48*ma.SR,fc),1);
channel(ch,x) = (1-atOutput(mix))*atOutput(x) + atOutput(mix)*wet with {
    filtered = select2(pre,x,lowpass(hz/2,x));
    reduced = reduce(ch,filtered)*atOutput(oneBitTrim);
    cutoff = max(1,atOutput(hz*0.5*pow(2,octaves)));
    coupled = select2(atOutput(post),reduced,lowpass(cutoff,reduced)) : fi.highpass(1,5);
    bias = align(radius+1,silentCode);
    wet = coupled + bias*atOutput(oneBitTrim*exp(-2*ma.PI*5*(ba.time+radius+1)/ma.SR));
};
process = channel(0),channel(1);
