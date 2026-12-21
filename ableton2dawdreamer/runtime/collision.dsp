import("stdfaust.lib");
model = library("physical.lib");

voice(freq,gain,gate) = excite <: channel(1),channel(-1) : par(i,2,*(level(p.level+modulate(13)))) with {
    trigger = gate>gate';
    age = model.elapsed(trigger);
    started = max(gate)~_;
    key = 12*log(max(1,freq)/261.625565)/log(2);
    velocity = (127*ba.sAndH(gate,gain)-68)/635;
    scaled(x,k,v) = x + k*key/635 + v*velocity;
    unit = model.unit;
    signed(x) = min(1,max(-1,x));
    level(x) = pow(2*model.knob(unit(x)),2);
    strength(x) = ba.db2linear(60*(model.knob(unit(x))-.504));

    routing(i,t) = sum(j,2,p.amount(i,j+1)*(p.target(i,j+1)==t))/5;
    host(t) = p.midiBend*p.PitchBendAmount(1)*(p.PitchBendTarget(1)==t)/5 +
        sum(j,2,(p.midiWheel*p.ModWheelAmount(j+1)*(p.ModWheelTarget(j+1)==t)
            +p.midiPressure*p.ChannelPressureAmount(j+1)*(p.ChannelPressureTarget(j+1)==t))/5);
    osc(i) = unit(p.depth(i)+velocity*p.velDepth(i)+host(15+i))*
             model.lfo(p.wave(i),speed,p.phase(i)/360,t) with {
        speed = p.speed(i)*model.ratio(key*p.keyRate(i)/5+48*host(13+i));
        t = select2(p.reset(i),ba.time/ma.SR,age);
    };
    signal(i,t) = ba.if(p.lfoOn(i)*(routing(i,t)!=0),routing(i,t)*osc(i),0);
    modulate(t) = host(t)+sum(i,2,signal(i+1,t));

    // A compliant impact has a longer contact time and attenuates high modes.
    mallet = strength(volume)*(.147*u*exp(1-u))*(1-grain*grain+grain*color) with {
        volume = scaled(p.malletVolume,p.malletKeyToVolume,p.malletVelToVolume);
        stiffness = unit(scaled(p.malletStiffness,p.malletKeyToStiffness,p.malletVelToStiffness)+modulate(1));
        // Stiffness selects one of 128 exponentially spaced contact times.
        tau = min(.016,.079*pow(2475,0-floor(model.steps(stiffness))/127));
        u = (age+.25/ma.SR)/tau;
        grain = unit(scaled(p.malletNoiseAmount,p.malletKeyToNoiseAmount,p.malletVelToNoiseAmount));
        color = no.noise : fi.lowpass(2,100*pow(180,p.malletNoiseColor));
    };
    noise = .009*strength(volume)*env*filtered with {
        volume = scaled(p.noiseVolume,p.noiseKeyToVolume,p.noiseVelToVolume)+modulate(3);
        seconds(x) = .005*pow(2000,x);
        env = en.adsr(seconds(p.noiseAttack),seconds(p.noiseDecay),p.noiseSustain,seconds(p.noiseRelease),gate);
        center = unit(scaled(p.noiseFreq,p.noiseKeyToFreq,p.noiseVelToFreq)+env*p.noiseSweep/5+modulate(2));
        f = 20*pow(1000,center);
        q = .7*pow(20,p.noiseQ);
        filtered = no.noise <: ba.selectn(4,p.noiseMode,(fi.svf.lp(f,q),fi.svf.hp(f,q),fi.svf.bp(f,q),fi.svf.notch(f,q)));
    };
    excite = started*(ma.SR/48000.0)*(ba.if(p.malletOn,mallet,0)+ba.if(p.noiseOn,noise,0));

    body(i,side,x) = level(p.volume(i))*model.ratio(min(48,tracking+p.transpose(i)))*(1-max(0,side*pan))*output with {
        listen = select2(side>0,p.right(i),p.left(i));
        target = 4+5*(i-1);
        pan = signed(p.pan(i)+key*p.keyPan(i)/635+modulate(target+2));
        pitch = (p.pitchEnv(i)+velocity*p.velStartTranspose(i))*exp(0-age/(.001*pow(10000,p.pitchTime(i))));
        tracking = key*p.tuning(i)+p.bend;
        hz = model.frequency(tracking+p.transpose(i)+.01*p.fine(i)+48*pitch+12*modulate(target));
        duration = unit(scaled(p.decay(i),p.keyDecay(i),p.velDecay(i)));
        decay = model.loss(duration*(1-(1-gate)*p.release(i)));
        damp = signed(scaled(p.material(i),p.keyDamp(i),p.velDamp(i)));
        stretch = signed(p.stretch(i)+velocity*p.velInharmonics(i));
        radius = unit(scaled(p.radius(i),p.keyRadius(i),p.velRadius(i)));
        opening = unit(p.opening(i)+velocity*p.velTubeOpening(i)+modulate(target+3));
        hit = unit(p.hit(i)+p.randomHit(i)*ba.sAndH(trigger,no.noise)+modulate(target+1));
        sound(0) = model.solid(p.count(i),\(j).(p.geometry(i,j)),hz,decay,damp,stretch,p.brightness(i),hit,listen,p.bleed(i),x);
        sound(1) = model.bore(p.shape(i),hz,decay,radius,opening,x);
        output = sound(int(p.shape(i)>=5));
    };
    // Pass excitation through each bank once, including in series.
    channel(side) = network(p.enabled(1),p.enabled(2),p.parallel) with {
        first = body(1,side);
        second = *(1+modulate(8)) : body(2,side);
        network(0,0,z) = *(0);
        network(1,0,z) = first;
        network(0,1,z) = second;
        network(1,1,0) = first <: _,second : +;
        network(1,1,1) = _ <: first,second : +;
    };
};
