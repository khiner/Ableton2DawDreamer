import("stdfaust.lib");
clipper = library("analog_clip.lib");
import("saturator_hq.lib");
drive = ba.db2linear(hslider("drive_db",0,-36,36,0.001));
output = ba.db2linear(hslider("output_db",0,-36,0,0.001));
mix = hslider("mix",1,0,1,0.0001);
curve = nentry("curve",6,0,7,1);
post = nentry("post",0,0,2,1);
dc = checkbox("dc");
hq = checkbox("hq");
colorEnabled = nentry("color",1,0,1,1);
base = colorEnabled*hslider("base_db",0,-36,36,.0001);
freq = hslider("color_hz",1000,29.99999,18500,.0001);
width = hslider("width",.3,0,1,.00001);
depth = colorEnabled*hslider("depth_db",0,-24,24,.0001);
threshold = ba.db2linear(hslider("threshold_db",-50,-50,0,.0001));
wsDrive = hslider("ws_drive",1,0,1,.00001);
wsLin = hslider("ws_lin",.5,0,1,.00001);
wsCurve = hslider("ws_curve",.05,0,1,.00001);
wsDamp = hslider("ws_damp",0,0,1,.00001);
wsPeriod = hslider("ws_period",0,0,1,.00001);
wsDepth = hslider("ws_depth",0,0,1,.00001);

clip(limit,x) = min(limit,max(-limit,x));
analog = clipper.analog(8);
hardClip = clip(1);
bass(x) = ma.signum(x)*ba.if(abs(x)<=threshold,abs(x),threshold+(1-threshold)*(1-exp((threshold-abs(x))/max(.000001,1-threshold))));
medium(x) = ma.signum(x)*ba.if(abs(x)<1./3,2*abs(x),1-3*pow(max(0,2./3-abs(x)),2));
waveshape(x) = (1-wsDrive)*v + wsDrive*(wsLin*v + sin(2*ma.PI*wsCurve*v*v)
               + .5*wsDepth*wsDepth*sin(ma.PI*v*(1+24*wsPeriod)))*damping
with {
    v = clip(10,x);
    power = 1+pow(10*v,4);
    damping = power/(power+64*wsDamp);
};
// Two cascaded DC blockers with unity impulse feedthrough.
dcblock(hz) = seq(stage,2, fi.zero(1) : fi.pole(1-hz/ma.SR));
shape(x) = ba.selectn(8,curve,choices)
with {choices = analog(x),sin(ma.PI/2*hardClip(x)),bass(x),medium(x),atan(10*clip(4,x))/atan(10),
                sin(ma.PI*clip(9,x)/2),hardClip(x),dcblock(44.1,waveshape(x));};
color(sign,x) = fi.svf.bell(40,.1,sign*base,x) : fi.svf.bell(freq,2-1.7*width,sign*depth);
wet(x) = select3(post,y,analog(y),hardClip(y))
with { input = color(1,ba.if(dc,dcblock(176.4,x),x))*drive;
       y = output*color(-1,ba.if(hq,satOversample(shape,input),shape(input))); };
channel(x) = (1-mix)*ba.if(hq,x@16,x) + mix*wet(x);
process = channel,channel;
