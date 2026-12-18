import("stdfaust.lib");
rate = hslider("rate",1,0.1,15,0.000001);
depth = hslider("amount",0.5,0,1,0.000001);
mix = hslider("wet",0.5,0,1,0.000001);
wet = .5*(1-cos(mix*ma.PI));
level = hslider("output",1,0,2,0.000001);
restart = checkbox("restart_on_signal");
mode = hslider("mode",0,0,2,1);
width = hslider("width",1,0,1,.000001);
feedback = (1-2*checkbox("invert_feedback"))*hslider("feedback",0,-.99,.99,.000001);
warmth = hslider("warmth",0,0,1,.000001);

process(l,r) = channel(l,mid+width*side),channel(r,mid-width*side) with {
    active = ba.countdown(32,max(abs(l),abs(r))>1e-12)>0;
    cycle = os.hs_phasor(1,rate,restart*(active>active'));
    motion(phase) = sin(2*ma.PI*(cycle+phase));
    ensembleLag(phase) = ma.SR*(.0136+.00333*depth*depth*motion(phase));
    taps(base,phase,x) = select2(mode==1,main,(main+de.fdelay3(1024,ensembleLag(phase),x))/2) with {
        capacity = ba.selectn(3,mode,2048,1024,4096);
        lag = ba.selectn(3,mode,ma.SR*base*(1+depth*depth*motion(0)),ensembleLag(-1./3),
                         max(1,ma.SR*.02181*depth*depth*(1+motion(0))));
        main = de.fdelay3(capacity,lag,x);
    };
    color(x) = x+warmth*(fi.highpass(1,5,fi.lowpass(3,6700,curve))-x)
        with { curve = .25*sin(max(-1 * ma.PI / 2, min(ma.PI / 2,2*ma.PI*(x+.02)))); };
    loop(base,phase) = (+ : taps(base,phase)) ~ (ma.tanh(_/1.33) : *(1.33) : *(feedback));
    wetChannel(base,phase,x) = color(loop(base,phase,select2(mode==1,x,(l+r)/2)));
    left = wetChannel(.0035,0,l);
    right = wetChannel(.0035*(1-width/2),1./3,r);
    mid = (left+right)/2;
    side = (left-right)/2;
    channel(x,y) = cos(wet*ma.PI/2)*x + level*sin(wet*ma.PI/2)*y;
};
