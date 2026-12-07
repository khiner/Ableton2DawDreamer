import("stdfaust.lib");
clipper = library("analog_clip.lib");
drive = hslider("drive",0.5,0,1,0.0001);
toneAngle = hslider("tone",0.5,0,1,0.0001)*ma.PI/2;
mixAngle = hslider("mix",1,0,1,0.0001)*ma.PI/2;
inputGain = (2.0/3.0)*ba.db2linear(36*drive);
center = hslider("center_hz",1000,50,20000,.001);
octaves = hslider("octaves",2,.5,9,.00001);
dynamics = hslider("dynamics",0,0,1,.00001);
edge = pow(2,octaves/2);
bp = fi.svf.hp(min(ma.SR*.49,center/edge),.70710678) : fi.svf.lp(min(ma.SR*.49,center*edge),.70710678);
biasedCubic = ef.cubicnl(0,1.0/6.0);
shape(x) = 1.5*(biasedCubic(x)-biasedCubic(0));
predict(d,x) = x + d*(x-x');
sample(d,x) = predict(d,x) + d*(d+1)*0.5*(x-2*x'+x'');
distort(x) = sum(i,8,shape(sample((i+.5)/8,x)))/8;
color(x) = cos(toneAngle)*low + sin(toneAngle)*(x-low)
with { low = fi.lowpass(1,ma.SR*0.007255,x); };
wet = *(inputGain) : distort : fi.highpass(1,14.4) : color : clipper.analog(5);

process(l,r) = channel(l,bl),channel(r,br) with {
    channel(x,filtered) = cos(mixAngle)*x + sin(mixAngle)*restore*wet(filtered/compress);
    bl = bp(l);
    br = bp(r);
    phaseWeight = pow(dynamics,4);
    floorGain = ba.db2linear(-18*dynamics);
    // A shared stereo detector feeds the normalization and restoration stages.
    // Read its input at separate fractional phases when the control is high:
    // extrapolating the rectified gain can overshoot at polarity changes.
    sense(phase) = abs(max(predict(phase,bl),predict(phase,br)));
    detector(s) = pow(pow(floorGain,knee)+pow(strength*pow(s,exponent),knee),1/knee)
    with {
        strength = 2.86*pow(dynamics,.67);
        knee = 3.4-.63*phaseWeight;
        exponent = .87-.04*phaseWeight;
    };
    compress = detector(sense(1.55-1.69*phaseWeight));
    linearRestore = max(0,predict(1.5,compress));
    alignedRestore = detector(sense(3.2));
    makeup = 1+.04*dynamics*(1-phaseWeight);
    restore = ba.if(dynamics>0, makeup*(linearRestore+(alignedRestore-linearRestore)*phaseWeight),1);
};
