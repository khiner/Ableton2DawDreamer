import("keyboard.lib");

seconds(x) = .005*pow(3000,knob(x));
pressure(target) = p.opHostChannelPressure*sum(i,2,
    (p.ChannelPressureTarget(i+1)==target)*p.ChannelPressureRange(i+1));
// Allow half a float32 step at the upper end of the 128-position dial.
// Otherwise constant folding can drop a saved setting by one detent.
detent(x) = floor(steps(x)+2.0^-18)/127;
centered(x) = select2(x==.5,detent(x),.5);

// Parallel reflections with a diffuser and frequency-dependent absorption.
body(x) = select2(p.useBody,x,cos(mix)*x + sin(mix)*wet) with {
    mix = ma.PI/2*centered(p.bodyMix);
    rt60 = .04*pow(15,detent(p.bodyDecay));
    highpass = ma.SR/(ma.SR+124*pow(35,detent(p.bodyLowCut)));
    absorption = .5*(pow(14,detent(p.bodyHighCut))/.7-1);
    path(i) = (+ : de.delay(1024,p.path(i)-p.diffuser(i))
        : fi.allpass_comb(256,p.diffuser(i),p.scatter)
        : fi.zero(1) : fi.pole(highpass)
        : *(gain*(1-pole)) : fi.pole(pole)) ~ _ with {
        loss = log(1000)*p.path(i)/(ma.SR*rt60);
        gain = highpass*exp(0-loss);
        pole = min(.9999,1-44100/ma.SR*(1-ma.tanh(absorption*loss)));
    };
    wet = .35*sum(i,4,x : path(i));
};

// Allpass delay preserves string energy. The low-pass pole sets the
// high-frequency loss on each round trip.
allpass(d,x) = (+(x'+k*x)) ~ *(0-k) with { k=(1-d)/(1+d); };
lowpass(pole,x) = (+(a*(x+x'))) ~ *(1-2*a) with { a=1/(1+pole); };

// Solve a*z^2 + b*z = c without subtracting nearly equal terms.
root(a,b,c) = 2*c/(b+sqrt(max(0,b*b+4*a*c)));

// Two opposing springs stop the string. Solve the displacement at
// the nut implicitly, dropping either spring when contact breaks.
stoppedString(force,skin,fret,dt,hit) = nut ~ _ : !,_ with {
    preload = sqrt(force);
    threshold(k) = preload/k+2*dt*force*((skin+fret)/k)^2;
    nut(previous,x) = next,x-(next-z)/dt with {
        z = previous*(1-hit);
        free = z+2*dt*x;
        upper = free >= 0-threshold(skin);
        lower = free <= threshold(fret);
        a = upper*skin;
        b = lower*fret;
        next = root(2*dt*(a^2-b^2),1+4*dt*preload*(a+b),free-2*dt*force*(upper-lower));
    };
};

synth(f,v,g,prior) = output <: _,_ with {
    hit = g>g';
    started = max(g)~_;
    age = elapsed(hit);
    velocity = ba.sAndH(g,v);
    key = semitones(ba.sAndH(g,f));
    keyOctaves = (key+9)/12;
    keyboard = min(1,max(-1,keyOctaves/4));
    random = ba.sAndH(hit,no.noise);
    // Delay and fade share a logarithmic clock, with zero bypassing the stage.
    vibSpeed = unit(p.vibratoSpeed+pressure(3));
    vibRate = (.25+9.75*select2(vibSpeed==.5,knob(vibSpeed),.5))*(1+.1*p.vibratoError*random);
    sweep(x,start,range) = (x>0)*start*pow(range,knob(x));
    vibTime(x) = sweep(x,.05,100);
    amount = unit(p.vibratoAmount+pressure(2));
    vibDepth = sweep(amount,.0024,2/.0024);
    // With no fade, the measured oscillator starts roughly 8 ms into its cycle.
    vibPhase = (age+.008*(p.vibratoFadeIn==0))*vibRate;
    vibrato = p.useVibrato*rise(age,vibTime(p.vibratoDelay),vibTime(p.vibratoFadeIn))
        *sin(2*ma.PI*vibPhase)*(vibDepth+p.opHostModWheel*p.ModWheelTarget);
    glide = portamento(f,prior,hit,age,p.proportional);
    pitch = key*p.tracking + p.tune + random*p.pitchError + glide + vibrato + p.opHostPitchBend*p.bendRange;
    octaves = (pitch+9)/12;
    pitchRatio = octaveRatio(octaves);
    hz = min(.47*ma.SR,middleC*pitchRatio);
    scale = octaveRatio(.1*octaves);

    // Exciter type and control modulation.
    bow = p.useExcitator*(p.excitation==0);
    bounce = p.useExcitator*(p.excitation==2);
    pluck = p.excitation==3;
    depth(k,m) = ma.sinh(k*m)/ma.sinh(k);
    // Signed depths span a tenth of an octave to sixteen octaves.
    // Position and bow pressure keep the minimum positive depth at zero.
    touch = (127*velocity-1)/126;
    sensitivityAt(dial,m) = select2(m<0,1,-1)*.1*pow(160,dial(abs(m)));
    sensitivity = sensitivityAt(detent);
    velocityRatio(dial,m) = octaveRatio(touch*sensitivityAt(dial,m)*(m!=0));
    keyedKnob(x,k) = detent(x)+keyboard*depth(4.5,k);
    speedKnob = keyedKnob(p.excitatorVelocity,p.excitatorVelocityKbdMod);
    forceKnob = keyedKnob(p.excitatorParameterX,p.excitatorParameterXKbdMod);
    stiffnessKnob = keyedKnob(p.excitatorStiffness,p.excitatorStiffnessKbdMod);

    position(x,absolute) = min(.5,.05*pow(10,min(1,x))*select2(absolute,1,pitchRatio));
    contactPoint = detent(p.geoExcitatorPosition)
        +log(2)/log(10)*(touch*sensitivity(p.geoExcitatorVelMod)+keyOctaves*sensitivity(p.geoExcitatorKbdMod));
    // Both saved damper position depths track key, even at fixed velocity.
    padTravel = depth(5,p.geoDamperKbdMod)+depth(5,p.geoDamperVelMod);
    padPoint = detent(p.geoDamperPosition)+keyOctaves*(1./16+5*padTravel);
    stop = max(.01,position(padPoint,p.geoDamperAbsolute));
    // Hammer mass and pick reach use the lower step even when the saved
    // depth falls less than half a float32 step below a dial boundary.
    impactDial(x) = floor(steps(x))/127;
    speedRatio = velocityRatio(detent,p.excitatorVelocityVelMod);
    stiffnessRatio = velocityRatio(detent,p.excitatorStiffnessVelMod);
    impactRatio = velocityRatio(impactDial,p.excitatorParameterXVelMod);
    travel(base,multiplier,range) = base+log(multiplier)/log(range);
    speed = max(0,travel(speedKnob,speedRatio,select2(pluck,10000,500)));
    forceControl = travel(forceKnob,impactRatio,select2(pluck,1000,100));
    stiffness = unit(travel(stiffnessKnob,stiffnessRatio,1e8));

    finger = unit(p.terminationFingerForce+keyboard*depth(4.5,p.terminationFingerForceKbdMod)
                 +velocity*depth(4.5,p.terminationFingerForceVelMod));
    keyed(x,k) = unit(x+keyboard*k);
    mass = keyed(p.damperMass,p.damperMassKbdMod);
    hardness = keyed(p.damperStiffness,p.damperStiffnessKbdMod);
    contact = keyed(p.damperVelocity,p.damperVelocityKbdMod);

    // A gated pad excites the string on both strokes, even with the exciter off.
    gated = p.useDamper*p.damperGated;
    offAge = elapsed(g);
    pad = p.damperDamping;
    damping = keyed(p.stringDamping,p.stringDampingKbdMod);
    decay = keyed(p.stringDecay,p.stringDecayKbdMod);
    // One round trip through the string. A first-order allpass models
    // stiffness. A low-pass removes more energy from the upper modes.
    heldLoss = p.stringLoss/(scale*pow(1000,detent(decay)));
    // At key-up the string changes its round-trip gain over 10 ms.
    releaseLoss = heldLoss*pow(1000,detent(p.stringDecayRatio))*(p.stringDecayRatio>0);
    blend = unit(offAge/.01);
    roundTrip = (1-blend)*exp(0-heldLoss/hz)+blend*exp(0-releaseLoss/hz);
    // Give moving contacts a smooth release with a finite endpoint.
    tail = max(0,1-(offAge/p.maxRelease)^4)^18;
    inharmonicity = unit(centered(p.stringInharmonicity)+pressure(5));
    bend = 1+20*(.001+.999*inharmonicity)/pitchRatio;
    cutoffHz = 200*scale*pow(1000,detent(damping));
    pole = ma.SR/(ma.PI*cutoffHz);
    clampForce = .032*scale*pow(10000,detent(finger));
    support(x) = sqrt(.011*pitchRatio*pow(1e9,detent(x)-.5));
    skin = support(p.terminationFingerStiffness);
    fret = support(p.terminationFretStiffness);

    // A bouncing hammer can still hit the string after key-up.
    active = p.useExcitator*select2(bounce,g,started)*ba.sAndH(hit,pluck | (speed>1./6));

    // Mute old delay-line contents until this note reaches the tap.
    delay(d) = de.delay(8192,n) : *(age*ma.SR>=n)
        with { n = min(8192,max(0,int(d))); };
    // Unison keeps the first string at the played pitch.
    waveguide(i) = guide : !,!,!,!,!,_ : *(.92) with {
        // Contact parameters in units of string impedance and 48 kHz samples.
        rate = 48000.;
        dt = rate/ma.SR;
        gravity = 6.14/rate;
        impactSpeed(x) = .625*scale*pow(10000,x-.5);
        resistance(x) = .005*pow(100000,detent(x));
        spring = 40/rate;

        // Quadratic contact in series with a spring and dashpot. x and z
        // measure compression relative to static equilibrium. The pad starts
        // loaded at note-on and returns uncompressed at note-off.
        collide(inverseMass,k,drag,weight,gap,picking) = impact with {
            impact(enabled,restart,speedIn,accel,v0,x0,z0,left,right) =
                nextSpeed,nextTip,z+dt*(load-spring*z)*mobility,
                load+right,load+left,load with {
                on = enabled*select2(picking,1,restart | (v0>0));
                v = on*select2(restart,v0,speedIn);
                x = on*select2(restart,x0,0-gap-landing*preload/k);
                z = on*select2(restart,z0,0-landing*weight/spring);
                mobility = 1/(drag+dt*spring);
                compliance = dt*(1+dt*inverseMass+mobility);
                free = x+dt*(v+dt*accel-left-right+spring*z*mobility);
                preload = sqrt(weight*k);
                a = 1+2*preload*compliance;
                compression = root(k*compliance,a,free);
                pressure = compression*(k*compression+2*preload);
                touching = k*compression+preload>0;
                tip = select2(touching,free+weight*compliance,compression);

                // The pick travels at constant speed. Tip compression, support
                // travel and elastic bending under load consume its clearance.
                // Zero velocity keeps it disengaged until the next stroke.
                engaged = 1-(picking & touching & (tip+z+pressure>=reach));
                load = on*engaged*select2(touching,0-weight,pressure);
                nextSpeed = engaged*(v+dt*(accel-load*inverseMass));
                // Recoil is already in the next velocity. Carry forward
                // only the deflection of the string and contact spring.
                nextTip = tip+dt*dt*inverseMass*load;
            };
        };

        // A zero inverse mass makes the pick a fixed-speed driver.
        hammerMass = 8*pow(1000,forceControl-.5);
        reach = 3.125*pow(100,unit(forceControl));
        pickSpeed = .00625*scale*pow(500,speed);
        felt = (8e6/(rate*rate))*scale*pow(1e8,stiffness-.5);
        drag = select2(pluck,resistance(p.excitatorDamping),.5*pow(1e6,detent(p.excitatorDamping)-.5));
        // The bouncing hammer is pulled toward the string while held.
        // A single strike and a released hammer are pulled away.
        acceleration = gravity*(2*g*bounce-1)*(1-pluck)*active;
        strike = collide((1-pluck)/hammerMass,felt,drag,0,3,pluck)
            (active,hit,select2(pluck,impactSpeed(speed),pickSpeed),acceleration)
            : _,_,_,_,_,!;

        // A bow starts at the saved speed. Key and velocity modulation
        // take effect at the first millisecond tick.
        pressureRatio = octaveRatio(touch*sensitivity(p.excitatorParameterXVelMod));
        normal = 1.5625/sqrt(500)*(pow(500,forceKnob-.5)*pressureRatio);
        slipSpeed = .00625*scale*(pow(100,stiffnessKnob-.5)*stiffnessRatio);
        drawing = .0625*scale*(pow(10000,speedKnob-.5)*speedRatio);
        initial = .0625*pow(10000,detent(p.excitatorVelocity)-.5);
        bowSpeed = select2(int(age*ma.SR+.5)>=int(ma.SR/1000),initial,drawing);

        // The two incoming waves give the free string velocity. Friction
        // rises with relative speed until breakaway, then falls to zero.
        draw(v,x,z,left,right) = 0,0,0,load+right,load+left with {
            speedDiff = bowSpeed-left-right;
            limit = normal+slipSpeed;
            grip = abs(speedDiff)*normal/limit;
            slip = normal-9*(abs(speedDiff)-limit);
            load = g*ma.signum(speedDiff)*max(0,min(grip,slip));
        };
        exciter(0) = strike;
        exciter(1) = draw;
        step = exciter(bow) : _,_,_,branches;

        // Keep the string on an integer grid. Reserve two frames to
        // center the fourth-order Lagrange interpolator at the bridge.
        detune = min(.47*ma.SR/hz,ratio(i*(p.spread+pressure(4))));
        period = ma.SR/(hz*detune);
        // Subtract the phase delay of the bridge filters at the fundamental.
        u = tan(ma.PI*min(.49,detune*hz/ma.SR));
        phaseDelay = (atan(bend*u)+.5*atan(pole*u))/ma.PI;
        frames = max(6,period*(1-phaseDelay));
        grid = floor(frames+.5)-2;
        halfString = floor(.5*grid);
        point = position(contactPoint,p.geoExcitatorAbsolute);
        segment = max(1,floor(.5*grid*max(.025,point)));
        far = 2*(halfString-segment);
        near = grid-far;
        padLength = max(1,min(far-2,2*floor(halfString*stop)));
        span = .5*(far-padLength);

        // The pad starts in equilibrium against the string.
        padGravity = gravity*scale;
        padMass = 2.4*pow(5000,detent(mass));
        padFelt = .035*pow(1e8,detent(hardness)-.5)/scale;
        landing = gated*(g<g');
        lifting = gated*g;
        // Gravity is already balanced by the static load. Reverse its
        // direction during lift by subtracting twice that acceleration.
        scatter = collide(1/padMass,padFelt,resistance(pad),padMass*padGravity,0,0)
            (p.useDamper,hit+landing,(landing-lifting)*impactSpeed(detent(contact)),0-2*lifting*padGravity);
        crossing = scatter ~ (_,_,_,(delay(padLength-1) : *(-1))) : !,!,!,!,_,_;
        branches(a,b) = (a,b,crossing(delay(span,b))) : routeWaves;
        routeWaves(a,b,returning,load) = a,select2(p.useDamper,b,returning),readout(a,b,load);

        // Each end absorbs half the round-trip loss. The bridge filter
        // acts on the first reflection back to the exciter.
        bridge(x) = de.fdelay4(8,frames-grid,x) : lowpass(pole) : allpass(bend);
        supportFilter(x) = select2(p.useTermination,x,stoppedString(clampForce,skin,fret,dt,hit,x));
        back(x) = select2(p.useDamper,0-delay(far-1,x),delay(span-1,x)) : supportFilter : *(sqrt(roundTrip));
        reflected(x) = bridge(x)*sqrt(roundTrip);
        // Each recursive connection already accounts for one sample.
        guide = step ~ (_,_,_,(delay(near-1) : reflected : *(-1)),back);
        tapFrames = max(1,floor(.05*pow(10,p.pickupPosition)*.5*period));
        // Each point force sends a wave directly to the pickup and a
        // reflection of opposite sign via the nut.
        pickupAt(distance,x) = delay(abs(distance-tapFrames),x)-delay(distance+tapFrames,x);
        readout(a,b,force) = select2(p.usePickup,bridge(delay(near-segment,a)),
            (pickupAt(.5*far,b)+pickupAt(.5*padLength,force)) : lowpass(pole));
    };

    vibration = sum(i,p.unison,waveguide(i) : unisonDelay(i));
    strings = started*tail*max(p.useExcitator,gated)*vibration;

    lfoHz = p.lfoRate*pow(2,6*pressure(6));
    phase = os.hsp_phasor(1,lfoHz,hit,0);
    lfoTime(x) = sweep(x,.2,25);
    tick = (phase<phase') | hit;
    // Advance the same noise sequence at either render rate. Hold the
    // first value for one cycle before interpolating to the next one.
    advance(last) = select2(tick,last,1103515245*(int(last)+hit*int(key+69))+12345);
    held = float(advance ~ _)/2147483648.;
    previous = ba.sAndH(tick,select2(hit,held',held));
    lfo = p.useLFO*rise(age,lfoTime(p.lfoDelay),lfoTime(p.lfoFade))*ba.selectn(5,p.lfoWave,
        (sin(2*ma.PI*phase),4*abs(phase-.5)-1,2*(phase<.5)-1,held,
         previous+phase*(held-previous)));
    // Velocity modulates envelope time and peak in opposite directions.
    velocityOctaves = 4*(127*velocity-64)/63;
    attack = seconds(p.filterEnvelopeAttack)*pow(2,0-p.envAttackMod*velocityOctaves);
    env = p.useFilterEnvelope*pow(2,p.envAmpMod*velocityOctaves)*en.adsr(
        attack,seconds(p.filterEnvelopeDecay),p.filterEnvelopeSustain,seconds(p.filterEnvelopeRelease),g);
    tracking = (key+p.tune+9)/12;
    cutoff = modCutoff(knob(p.filterCutoffFrequency)+pressure(7),tracking,p.filterCutoffFrequencyKbdMod,
        lfo,p.filterCutoffFrequencyLFOMod+pressure(8),env,p.filterCutoffFrequencyEnvMod+pressure(9));
    res = modResonance(knob(p.filterQFactor)+pressure(10),tracking,p.filterQFactorKbdMod,
        lfo,p.filterQFactorLFOMod+pressure(11),env,p.filterQFactorEnvMod+pressure(12));
    filtered = select2(p.useFilter,strings,voiceFilter(p.filterMode,cutoff,res,strings));
    // Live saves the master level as BodyLevel even with the body disabled.
    volume = knob(p.bodyLevel);
    // Driven strikes can exceed unity. Live approaches a four-unit rail.
    saturate(x) = dry+3*ma.tanh((x-dry)/3) with { dry = max(-1,min(1,x)); };
    output = filtered : body : fi.highpass(1,20) : *(5*volume^2*max(0,1+pressure(1))) : saturate;
};
