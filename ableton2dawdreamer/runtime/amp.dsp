import("stdfaust.lib");
guitar = library("guitar.lib");

model = nentry("model",0,0,6,1);
pick(a,b,c,d,e,f,g) = ba.selectn(7,int(model),(a,b,c,d,e,f,g));
gain = hslider("gain",5,0,10,.001);
volume = hslider("volume",5,0,10,.001);
tone(x,cut,boost) = max(0,t)*boost + min(0,t)*cut with { t = (x-5)/5; };

// Opening the Clean gain pot first fills in the mid scoop as it loads
// the bright cap. Above the knee the treble shelf continues to fall.
clean = model==0;
opening = min(4,max(0,gain-5));
loading = min(1,opening/1.25);
trebleTravel = max(0,opening-1.25)/2.75;
// Clean tapers in amplitude, approaching silence continuously at zero.
cleanDrive = low + opening - .45*max(0,opening-2.5) with {
    g = min(5,gain);
    low = .06*g*min(1,.25+1.75*g) + .13*max(0,g-1.25) + .17*max(0,g-3.75);
};

// Input coupling, low-frequency resonance, mid scoop and bright cap.
// Each column corresponds to a model in Live's selector order.
front = fi.svf.hp(pick(103,74,45,37,46,38,41),pick(1.18,.8,1.99,1.46,1.76,1.62,1.69))
      : fi.svf.bell(pick(120,117,110,110,112,98,111),pick(2.47,1.16,.384,.25,1.21,.565,.318),
                    pick(3.79,11.93,21.87,16.15,23.42,14.34,21.52))
      : fi.svf.bell(pick(511,580,634,828,477,656,1010),pick(.51,.75,1.05,1.3,.87,.57,.73),
                    pick(-7.66+1.6*loading,-4.23,-7.92,-1.05,-3.49,-7.55,-5.79))
      : fi.svf.hs(pick(2647,2499,1732,1683,1338,11000,2027),pick(.65,.65,.6,.61,.94,.64,.68),
                  pick(27.79-2*trebleTravel,20.83,38.54,34.23,5.76,2.02,34.01))
      : fi.svf.lp(pick(20000,17730,19310,18860,7400,4000,18830),.707);

// Pot response in dB relative to noon. Continue the first slope below 1.
taper(x,low,mid,upper,high) = low + (mid-low)*min(1,(x-1)/1.5)
    - mid*ramp(2.5) + upper*ramp(5) + (high-upper)*ramp(7.5)
    with { ramp(start) = min(1,max(0,(x-start)/2.5)); };

// The high-gain channels also change the low end with the drive setting.
// At the end stop the gain pot disconnects the input.
drive = fi.svf.hs(ba.if(clean,15000,3700),ba.if(clean,.25,.65),brightness)
      : fi.svf.ls(220,.52,0-boost)
      : *(ba.if(clean,cleanDrive*ba.db2linear(inputDB),ba.db2linear(inputDB+driveDB+boost)*(gain>0))) with {
    inputDB = pick(-15.79,-7.58,-13.79,-4.52,10.83,30.72,-24.36);
    // Heavy's low-gain taper rises faster between 1 and 2 than a dB ramp.
    heavyKnee = heavy*max(0,min(3.8*(gain-1),2.4*(2.5-gain)));
    driveDB = heavyKnee + taper(gain,pick(0,-25,-19,-26,-44,-44,-11),pick(0,-10,-10,-9.5,-26,-26,-4.6),
                    pick(0,12,5.4,7.4,5.6,5.6,7.2),pick(0,13,10,14,20,20,15));
    brightness = tone(10-gain,pick(0,11,8,9,17,17,0),pick(7.5,7,13,14,1,1,0)) - clean*9*loading;
    // Heavy's low-gain bass shelf flattens below 200 Hz.
    boost = pick(0,0,0,0,1,1,0)*15*min(1,abs(gain-5)/2);
};
heavyInput = fi.svf.ls(180,.57,0-5*heavy*min(1,max(0,5-gain)));

bass = hslider("bass",5,0,10,.001);
middle = hslider("middle",5,0,10,.001);
treble = hslider("treble",5,0,10,.001);
presence = hslider("presence",5,0,10,.001);
// Heavy's tone controls share a midrange resonance. Cutting treble also
// raises the passband below it, even with the other pots at noon.
heavy = model==5;
travel(x) = max(-1,min(1,(x-5)/2.5));
cutTreble = max(0,0-travel(treble));
heavyMid = 4.5*travel(middle) - 4*travel(bass) + 1.8*cutTreble;
stack = fi.svf.ls(235,.66,tone(bass,pick(13,13,15,6,7,3,9),pick(6,6,4,3,5,5,3)))
      : fi.svf.bell(ba.if(heavy,810,740),ba.if(heavy,.95,.74),ba.if(heavy,heavyMid,tone(middle,pick(5,5,1,6,2,8,5),pick(3,3,7,4,2,5,3))))
      : fi.svf.hs(ba.if(heavy,1600,1100),.71,ba.if(heavy,6*max(0,(treble-5)/5)-10*cutTreble,
                       tone(treble,pick(9,9,18,8,7,6,11),pick(12,12,8,4,7,7,6))))
      : *(ba.db2linear(heavy*(4.5*cutTreble+travel(middle))));
air = fi.svf.hs(ba.if(heavy & (presence<5),10500,4300),.57,
                tone(presence,pick(15,15,13,5,6,8,2),pick(5,5,13,20,1,15,10)));

// Split the frequency-dependent saturation threshold around the nonlinear
// stage so its two shelves cancel in the small-signal limit.
limitDB = pick(-20.5,-20.3,-.55,-24.81,-36.6,-24.5,1);
headroom(sign) = fi.svf.bell(110,pick(1,1.55,1,1,2.55,1.3,1),sign*pick(0,6,0,0,15,5,0))
               : fi.svf.ls(290,pick(.57,.45,.84,.49,.45,.45,.45),
                           sign*pick(6,-12+2*(gain-5),-3.74,4.53,6,11.5,14))
               : fi.svf.hs(2050,.68,sign*pick(6,4.2,-4.93,4.94,13.7,9,-3.68));
// Blues and Heavy drive the power stage as the master opens up.
blues = model==2;
above(level) = max(0,volume-level);
master = pick(cleanLevel,standard,bluesLevel,standard,standard,standard,standard) with {
    t = above(5);
    cleanLevel = volume/5 + .6*above(50.0/9) + .4*above(20.0/3);
    standard = (min(1,volume/5)+t*(.6+.08*t))
             * ba.db2linear((model==5)*taper(max(1,volume),1.1,-1.4,-4.8,2));
    bluesLevel = min(1.07,.018*min(1,volume)^3+.2455*above(1)) + 4.43*above(9)^4;
};
masterDrive = pick(1,1,max(1,master),1,1,pow(max(.001,master),.38),1);
// Model the Blues bass boost and phase lag with a bypass capacitor.
// Its pole moves up as the volume pot opens.
bypassCap(x) = x+boost*fi.lowpass(1,pole,x) with {
    pole = 6+ma.SR*.031*above(6.6);
    boost = blues*min(1,10-volume)*ma.SR*.0086*(above(5.55)+above(6.6))/pole;
};
masterTone = bypassCap : fi.svf.hs(3400,.5,rolloff) with {
    rolloff = (model==6)*tone(volume,-7,-13) - blues*13*above(9)^2;
};
// Clean's incremental gain rises with signal level before clipping at the rails.
clip(x) = select2(clean,ma.tanh(x+bias)-ma.tanh(bias),v/pow(1+v^6,1.0/6)) with {
    bias = pick(.12,.23,.09,.15,.05,.07,.04);
    v = x*(.92+.42*abs(x)/(.05+abs(x)));
};
// Preserve the phase rotation of the wet path for parallel blends.
phase(x) = delayed : fi.tf2(a,b,1,b,a) with {
    // Keep the Clean allpass resonance and group delay fixed in seconds.
    a = pick(pow(.445,48000/ma.SR),.55,.39,.41,.24,.27,.39);
    b = pick(-2*sqrt(a)*cos(2*ma.PI*15000/ma.SR),.49,.34,.43,-.15,-.18,.31);
    invert = fi.tf1(-.634,1,-.634);
    advance = clean*(3-ma.SR/15000);
    pole = advance/(2-advance);
    delayed = select2(model==1,x,x : invert : invert : *(-1))@2 : fi.tf1(pole,1,pole);
};
powerStage = headroom(-1) : *(masterDrive*ba.db2linear(0-limitDB)) : clip : headroom(1);
// Heavy's tone stack shapes even fully saturated harmonics.
voiced(x) = ba.if(heavy, x : heavyInput : masterTone : powerStage : stack, x : stack : masterTone : powerStage);
channel = front : drive : voiced : air : fi.highpass(1,18) : phase
        : *(master/masterDrive*ba.db2linear(limitDB));
process = guitar.stereo(channel);
