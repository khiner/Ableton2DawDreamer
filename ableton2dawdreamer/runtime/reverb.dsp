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
del(t) = de.delay(16384,int(t*ma.SR+0.5));

// A normalized Hadamard matrix mixes eight delay lines without adding energy.
// Per-line feedback loss sets the decay time independently of round-trip length.
times = (0.02131,0.02353,0.02647,0.02971,0.03173,0.03419,0.03713,0.04109);
line(i,x) = filtered*gain with {
    t = ba.take(i+1,times)*scale*(1+.35*(spacing-.375));
    base = int(ma.SR*t+.5)-1;
    wobble = modDepth*.0005*ma.SR*sin(2*ma.PI*(os.phasor(1,modHz)+i/8.));
    normal = de.fdelay(16384,base+wobble,x);
    // First-order allpass interpolation preserves the energy of held modes.
    total = t*ma.SR - .75;
    whole = int(total-.5);
    fraction = total-whole;
    coeff = (1-fraction)/(1+fraction);
    held = de.fdelay(16384,whole+wobble,x) : fi.tf1(coeff,1,coeff);
    delayed = ba.if(freeze,.96*held+.04*held',normal);
    gain = pow(.001,t*(1-hold)/(.94*rt60));
    loss(ratio) = pow(.001,t*(1/sqrt(ratio)-1)*ba.if(freeze,.425*(1-flat),1)/(.94*rt60));
    filtered = delayed + (loss(bass)-1)*fi.lowpass(1,bassHz,delayed)
                       + (loss(treble)-1)*fi.highpass(1,trebleHz,delayed);
};
network = (si.bus(16) :> si.bus(8) : par(i,8,line(i))) ~
          (ro.hadamard(8) : par(i,8,*(1/sqrt(8))));
scatterDelay(t) = int(ma.SR*t*density/.9472222328);
scatter = fi.allpass_comb(4096,scatterDelay(.0027),min(.95,.64*diffusion/.5479297042))
        : fi.allpass_comb(4096,scatterDelay(.0041),0-min(.95,.58*diffusion/.5479297042));
reflection(t,x) = de.fdelay(8192,int(t*scale*ma.SR+.5)+spinDepth*.000015*ma.SR*os.osc(spinHz),x);
early(x,y) = .045*x - .052*reflection(.0036,y) + .051*reflection(.00565,x)
           - .043*reflection(.00833,x) + .041*reflection(.00892,y);
// Separate stereo projections preserve different reflection levels at each ear.
project(weights) = par(i,8,*(ba.take(i+1,weights))) :> _;
// Route the first 47 ms of the calibrated scattering response to early reflections.
combTap(k,n) = select2(n==0,(1-k*k)*pow(abs(k),max(0,n-1))*
                        select2((k>0)*(n%2==0),1,-1),k);
earlyScatter(i,x) = sum(m,5,sum(n,4,delayed(m,n))) with {
    dt1 = scatterDelay(.0027);
    dt2 = scatterDelay(.0041);
    delayed(m,n) = combTap(.64,m)*combTap(-.58,n)*de.delay(4096,m*dt1+n*dt2,x)
        *(ba.take(i+1,times)*scale + (m*dt1+n*dt2)/ma.SR < .047*scale);
};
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
heldReadout(stopped,low,high) = project(par(i,8,weight(i))) : scatter with {
    weight(i) = ba.if(cut,ba.take(i+1,stopped),(1-rateMix)*ba.take(i+1,low)+rateMix*ba.take(i+1,high));
};
leftCut = (0.9754,-0.3304,0.3465,-1.2022,-0.2495,2.0018,-0.8394,-0.9943);
leftLow = (-0.6777,1.1322,0.4974,-0.7829,0.2766,-0.535,-0.4266,3.0391);
leftHigh = (-1.1182,0.7712,0.9642,-0.1132,1.0291,-0.7743,-1.8084,1.9555);
rightCut = (-0.3165,0.166,0.0387,-2.0508,-1.7198,0.0723,0.0616,-0.8679);
rightLow = (-0.0729,-0.9755,1.5903,0.0059,1.0341,0.4457,-0.493,-0.0961);
rightHigh = (-0.2846,-0.6385,0.5817,-0.3383,-0.038,-0.0416,1.359,0.8294);
earlyCloud(x,y) = early(x,y) : fi.allpass_comb(4096,int(.0049*scale*ma.SR),.56) : fi.allpass_comb(4096,int(.0063*scale*ma.SR),-.51);
// Split the calibrated room into early and late contributions. The early
// allpass cluster redistributes energy between the independently mixed buses.
room(l,r) = channel(1.352,.28,l,r,leftWeights,leftCut,leftLow,leftHigh,feedColor),
            channel(1.728,.075,r,l,rightWeights,rightCut,rightLow,rightHigh,_) with {
    eg = max(.024,earlyGain);
    dg = max(.014,diffuseGain);
    diffuse = dg*.197*pow(.001,.007/rt60);
    input = l,r,l+r,l-r,r,l,r-l,r+l;
    field = input : network;
    firstField = input : par(i,8,line(i) : earlyScatter(i));
    channel(g,feedEngage,x,y,weights,stopped,low,high,color) =
        g*(eg*early(x,y) + (eg-dg)*.594*earlyCloud(x,y)) + diffuse*late + (eg-dg)*.145*first
    with {
        // The two driven pickups transition independently to the held field.
        engage = ba.if(cut,.18,feedEngage);
        blend = freeze : si.smooth(ba.tau2pole(ba.if(freeze,engage,.35)));
        late = (1-blend)*(field : project(weights) : scatter)
             + blend*(field : heldReadout(stopped,low,high) : color);
        first = firstField : project(weights);
    };
};
stereo(l,r) = l*(1-cross)+r*cross, r*(1-cross)+l*cross with { cross = .5*(1-width); };
band(x) = hi : fi.highpass(1,75) : fi.lowpass(1,13500) with {
    lo = select2(hiCut,x,fi.highpass(2,max(20,filterHz*pow(2,-filterWidth/2)),x));
    hi = select2(loCut,lo,fi.lowpass(2,min(.45*ma.SR,filterHz*pow(2,filterWidth/2)),lo));
};
qualityFilter(x) = select2(quality==3,ba.selectn(3,min(quality,2),1.58,1.66,1.16)*fi.lowpass(1,5500+2700*quality,x),x);
excite = *(1-freeze*cut) : band : del(pre);
wetPath = (excite,excite) : room : (qualityFilter,qualityFilter) : stereo;
dryGain = cos(wet*ma.PI/2);
wetGain = sin(wet*ma.PI/2);
process = _,_ <: (*(dryGain),*(dryGain)),(wetPath : (*(wetGain),*(wetGain))) :> si.bus(2);
