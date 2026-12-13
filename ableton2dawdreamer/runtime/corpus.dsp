import("stdfaust.lib");
model = library("physical.lib");

// The optional MIDI input carries pitch relative to C3 and a gate.
corpus(l,r,key,g) = dry*l+wet*wide(a,b),dry*r+wet*wide(b,a) with {
    base = select2(p.trackPitch,ba.if(p.frequency==.5,0,96*model.knob(p.frequency)-48),
                   key+p.transpose+.01*p.fine);
    decay = model.loss(p.decay*(1-p.trackGate*(1-g)*p.release));
    drive = ba.db2linear(30*(model.knob(p.drive)-.5));
    mix = model.knob(p.wet);
    fade(x) = x*(2.64+x*(.37*x-2.01));
    dry = fade(1-mix);
    wet = fade(mix);
    wide(x,y) = .5*((1+p.width)*x+(1-p.width)*y);
    a = channel(1,p.left,l);
    b = channel(-1,p.right,r);
    channel(side,listen,x) = band(p.band,resonate(int(p.shape>=5),drive*x)+model.bleed(p.bleed,f,drive*x)) with {
        rate = p.speed*(1+p.stereo*p.spin*side*.5);
        angle = (p.offset+(1-p.stereo)*side*p.phase*.5)/360;
        mod = model.lfo(p.wave,rate,angle,ba.time/ma.SR);
        f = model.frequency(base+side*p.detune+12*p.lfoOn*model.knob(p.depth)*mod);
        resonate(0,s) = model.solid(p.count,\(i).(p.geometry(i)),f,decay,p.material,p.stretch,
                                    p.brightness,p.hit,listen,s);
        resonate(1,s) = model.bore(p.shape,f,decay,p.radius,p.opening,s);
    };
    band(0,x) = x;
    band(1,x) = x : fi.highpass(2,p.center/w) : fi.lowpass(2,min(.49*ma.SR,p.center*w));
    w = pow(2,p.bandwidth/2);
};
