import("stdfaust.lib");
pre = hslider("predelay",0.01,0.0005,0.25,0.000001);
rt60 = hslider("decay",0.85,0.2,60,0.000001);
wet = hslider("wet",0.5,0,1,0.000001);
width = hslider("stereo_width",1,0,1.2,.000001);
earlyGain = hslider("early_gain",1,0,2,.000001);
diffuseGain = hslider("diffuse_gain",1,0,2,.000001);
size = hslider("room_size",3,.22,500,.00001);
quality = hslider("quality",3,0,3,1);
loCut = checkbox("low_cut");
hiCut = checkbox("high_cut");
filterHz = hslider("filter_hz",830,20,20000,.01);
filterWidth = hslider("filter_width",5.85,.5,9,.001);
bassHz = hslider("bass_hz",90,20,20000,.01);
bass = select2(nentry("bass",1,0,1,1),1,hslider("bass_decay",1,.2,1,.00001));
trebleHz = hslider("treble_hz",4500,20,20000,.01);
treble = select2(nentry("treble",1,0,1,1),1,hslider("treble_decay",1,.2,1,.00001));
spacing = hslider("spacing",.375,0,1,.000001);
diffusion = hslider("diffusion",.5479297042,0,1,.000001);
density = hslider("density",.9472222328,.05,1,.000001);
spinHz = hslider("spin_hz",.2977,.01,10,.000001);
spinDepth = select2(nentry("spin",1,0,1,1),0,hslider("spin_depth",0,0,100,.000001));
modHz = hslider("mod_hz",.02,.01,10,.000001);
modDepth = select2(nentry("chorus",1,0,1,1),0,hslider("mod_depth",0,0,4.01,.000001));
freeze = checkbox("freeze");
flat = checkbox("freeze_flat");
cut = checkbox("freeze_cut");
// The continuously fed room enters its low-loss state in two stages.
// The weighted engagement time equals the Cut room's 65 ms, preserving
// the integrated feedback loss while the fast stage retains recent input.
hold = ba.if(cut,freeze : si.smooth(ba.tau2pole(.065)),
             .6*feedHold(.007)+.4*feedHold(.152));
feedHold(engage) = freeze : si.smooth(ba.tau2pole(ba.if(freeze,engage,.11)));
scale = pow(size/3,.3333333);
frames(t) = int(t*ma.SR+.5);
del(t) = de.delay(16384,frames(t));
attenuation(t) = pow(.001,t/rt60);

// A normalized Hadamard matrix mixes eight delay lines without adding energy.
// Per-line feedback loss sets the decay time independently of round-trip length.
times = (0.02131,0.02353,0.02647,0.02971,0.03173,0.03419,0.03713,0.04109);
line(i,x) = filtered*gain with {
    t = ba.take(i+1,times)*scale;
    wobble = modDepth*.0005*ma.SR*sin(2*ma.PI*(os.phasor(1,modHz)+i/8.));
    normal = de.fdelay(16384,frames(t)-1+wobble,x);
    // First-order allpass interpolation preserves the energy of held modes.
    total = t*ma.SR - .75;
    whole = int(total-.5);
    fraction = total-whole;
    coeff = (1-fraction)/(1+fraction);
    held = de.fdelay(16384,whole+wobble,x) : fi.tf1(coeff,1,coeff);
    delayed = ba.if(freeze,.96*held+.04*held',normal);
    feedback(elapsed) = pow(.001,elapsed/(.89*rt60));
    gain = feedback(t*(1-hold));
    loss(ratio) = feedback(t*(1/sqrt(ratio)-1)*ba.if(freeze,.425*(1-flat),1));
    filtered = delayed + (loss(bass)-1)*fi.lowpass(1,bassHz,delayed)
                       + (loss(treble)-1)*fi.highpass(1,trebleHz,delayed);
};
network = (si.bus(16) :> si.bus(8) : par(i,8,line(i))) ~
          (ro.hadamard(8) : par(i,8,*(1/sqrt(8))));
scatter = diffuser(.0027,.64) : diffuser(.0041,-.58) with {
    diffuser(t,g) = fi.allpass_comb(4096,int(ma.SR*t*density/.9472222328),
                                   ma.signum(g)*min(.95,abs(g)*diffusion/.5479297042));
};
// The room sums the inputs before they reach the reflecting surfaces.
// The ten strongest paths spread with the cube root of the volume.
// Larger volumes compensate for the longer path to the first surfaces.
roomGain = 1+.0008*size;
early(times,signs,phases,rates,x) = roomGain*(.048*direct + .062*attenuation(.009*scale)*cloud) with {
    // Spin modulates each reflection independently, in proportion to its
    // flight time. The input filter adds one sample after the delay line.
    path(i) = attenuation(t)*de.fdelay(65536,max(0,7+frames(pre+t)+motion),x) with {
        t = ba.take(i+1,times)*.001*scale;
        phase = os.phasor(1,spinHz*ba.take(i+1,rates));
        motion = .01*spinDepth*(t+.0025)*ma.SR*sin(2*ma.PI*phase+ba.take(i+1,phases));
    };
    direct = sum(i,5,ba.take(i+1,signs)*path(i));
    // Cancel the direct term of the allpass cascade.
    cloud = direct : fi.allpass_comb(4096,int(.0049*scale*ma.SR),.56)
                   : fi.allpass_comb(4096,int(.0063*scale*ma.SR),-.51) : +(direct*.56*.51)
                   : fi.lowpass(1,9000);
};
earlyL = early((3.547,5.5633,8.246,8.8305,12.778),(1,-1,-1,1,1),
               (1.23,1.58,.54,.89,.20),(.998,.982,1.023,1.007,1.014));
earlyR = early((0,2.29,10.619,15.003,17.2905),(1,1,-1,1,1),
               (.70,1.76,1.07,1.42,.38),(.99,1.043,1.03,1.015,.991));
// Separate stereo projections preserve different reflection levels at each ear.
project(weights) = par(i,8,*(ba.take(i+1,weights))) :> _ : scatter;
leftWeights = (.433,-.557,.137,.187,-1.126,-.583,.110,-.769);
rightWeights = (.102,1.087,-.153,.257,-.587,-.630,-.115,-.301);
// Frozen modal projections calibrated on Cut and continuously driven fields.
// Interpolate the driven readout between the two measured sample rates.
rateMix = min(1,max(0,(ma.SR-44100)/3900));
// Short dispersive pickup for the continuously driven left field.
feedColor(x) = x + (1-cut)*(1-rateMix)*color with {
    color = -.081004*x - .161015*de.delay(512,23,x) - .085824*de.delay(512,47,x)
            + .070329*de.delay(512,137,x) + .075026*de.delay(512,307,x);
};
heldReadout(stopped,low,high) = project(par(i,8,weight(i))) with {
    weight(i) = ba.if(cut,ba.take(i+1,stopped),(1-rateMix)*ba.take(i+1,low)+rateMix*ba.take(i+1,high));
};
leftCut = (0.9754,-0.3304,0.3465,-1.2022,-0.2495,2.0018,-0.8394,-0.9943);
leftLow = (-0.6777,1.1322,0.4974,-0.7829,0.2766,-0.535,-0.4266,3.0391);
leftHigh = (-1.1182,0.7712,0.9642,-0.1132,1.0291,-0.7743,-1.8084,1.9555);
rightCut = (-0.3165,0.166,0.0387,-2.0508,-1.7198,0.0723,0.0616,-0.8679);
rightLow = (-0.0729,-0.9755,1.5903,0.0059,1.0341,0.4457,-0.493,-0.0961);
rightHigh = (-0.2846,-0.6385,0.5817,-0.3383,-0.038,-0.0416,1.359,0.8294);
// Each reflection also reaches the opposite ear.
crossfeed = .13;
room(input) = channel(nearL+crossfeed*nearR,.28,leftWeights,heldReadout(leftCut,leftLow,leftHigh) : feedColor),
              channel(nearR+crossfeed*nearL,.075,rightWeights,heldReadout(rightCut,rightLow,rightHigh)) with {
    earlyIn = input : fi.highpass(1,120) : fi.highpass(1,20) : fi.lowpass(2,18000);
    nearL = earlyL(earlyIn);
    nearR = earlyR(earlyIn);
    // The spacing control moves the diffuse field behind the first reflections.
    // Scatter the input before the long lines. Without this stage large
    // rooms produce clusters of distinct echoes separated by quiet gaps.
    smear(t,k) = fi.allpass_comb(4096,int(t*ma.SR*scale),k);
    cluster = smear(.00109,.61) : smear(.00167,-.66) : smear(.00257,.58) : smear(.00379,-.7);
    spread(i) = .034*spacing + .0014*i*scale;
    injection = (.6,.6,1.2,0,.6,.6,0,1.2);
    field = input : del(pre) : fi.highpass(1,100) : fi.lowpass(1,14000) : cluster
          <: par(i,8,*(ba.take(i+1,injection)) : del(spread(i))) : network;
    // The allpass cascade preserves energy, but Live's density control
    // also changes the level of the diffuse field.
    densityGain = 1.055 + .58*pow(1-density,1.5);
    diffuse = max(.014,diffuseGain)*.196*attenuation(.007+.005*scale+.012*spacing);
    channel(pickup,feedEngage,weights,frozen) = max(.024,earlyGain)*pickup + diffuse*late with {
        // The two driven pickups transition independently to the held field.
        engage = ba.if(cut,.18,feedEngage);
        blend = freeze : si.smooth(ba.tau2pole(ba.if(freeze,engage,.35)));
        late = (1-blend)*densityGain*roomGain*(field : project(weights)) + blend*(field : frozen);
    };
};
stereo(l,r) = mid+side,mid-side with {
    // Account for correlated reflections when folding the room toward mono.
    correlation = 2*crossfeed/(1+crossfeed^2);
    norm = sqrt(.5/(1+width^2+correlation*(1-width^2)));
    mid = (l+r)*norm;
    side = width*(l-r)*norm;
};
// The input filters have different damping and asymmetric feed-forward
// taps. These normalized zeros are independent of the band frequency.
bandFilter(freq,q,b0,b1,b2) = fi.tf2(b0/d,b1/d,b2/d,2*(g*g-1)/d,(1-g/q+g*g)/d) with {
    g = tan(ma.PI*freq/ma.SR);
    d = 1+g/q+g*g;
};
band(x) = hi with {
    hp = min(.45*ma.SR,max(20,filterHz*pow(2,-filterWidth/2)));
    lp = min(.45*ma.SR,filterHz*pow(2,filterWidth/2));
    g2 = tan(ma.PI*lp/ma.SR)^2;
    lo = select2(hiCut,x,bandFilter(hp,.35,1.00936,-1.99998,.99066,x));
    hi = select2(loCut,lo,bandFilter(lp,.707,1.75745*g2,1.65685*g2,.5857*g2,lo));
};
qualityFilter(x) = select2(quality==3,ba.selectn(3,min(quality,2),1.58,1.66,1.16)*fi.lowpass(1,5500+2700*quality,x),x);
wetPath = + : *(1-freeze*cut) : band : room : (qualityFilter,qualityFilter) : stereo;
stereoGain(g) = *(g),*(g);
process = _,_ <: stereoGain(cos(wet*ma.PI/2)), (wetPath : stereoGain(sin(wet*ma.PI/2))) :> si.bus(2);
