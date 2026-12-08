import("stdfaust.lib");
level = ba.db2linear(hslider("gain_db",0,-24,24,.000001));
ceiling = ba.db2linear(hslider("ceiling_db",-0.3,-24,0,.000001));
release = hslider("release_ms",100,.01,3000.001,.000001)/1000;
link = hslider("link",1,0,1,.000001);
mode = hslider("mode",0,0,2,1);
look = hslider("lookahead",0,0,2,1);
auto = checkbox("auto_release");
windowScale = 1<<int(look);
ahead = int(.0015*windowScale*ma.SR+.5);
latency = ahead + 7*(mode==2);
span = 64*windowScale;

// Four peak samples per frame. The integer phase is the sample delayed by
// seven frames, and the other phases use windowed-sinc interpolation.
kernel(i,p) = sin(ma.PI*u)/(ma.PI*u)*(.42+.5*cos(ma.PI*u/8)+.08*cos(ma.PI*u/4))
with { u = i-7-p; };
interp(p,x) = sum(i,16,kernel(i,p)*de.delay(16,i,x))/sum(i,16,kernel(i,p));
truePeak(x) = (par(p,3,abs(interp((p+1)*.25,x))),abs(de.delay(16,7,x))) : ba.parallelMax(4);
detector(x) = select2(mode==2,abs(x),truePeak(x));
soft(x) = ceiling*ma.signum(x)*sqrt(ma.tanh((x/ceiling)*(x/ceiling)));
process = *(level),*(level) : limit;
limit(l,r) = channel(l,peakL),channel(r,peakR) with {
    peakL = detector(l);
    peakR = detector(r);
    linkedPeak = max(peakL,peakR);
    channel(input,own) = select2(mode==1,limited,soft(limited)) with {
        limited = de.delay(1024,latency,input)*gain;
        peak = own + link*(linkedPeak-own);
        required = min(1,ceiling*(1+.15*(mode==1))/max(peak,1e-12));
        held = ba.slidingMax(span+1,512,1-required);
        reduction(prev) = held+max(0,prev-held)*ba.tau2pole(release);
        history = held : si.onePoleSwitching(.11,.22);
        envelope = select2(auto,reduction ~ _,max(held,history));
        smooth = ba.slidingMeanp(span/2+1,256);
        gain = 1-(envelope : smooth : smooth : de.delay(512,max(0,ahead-span)));
    };
};
