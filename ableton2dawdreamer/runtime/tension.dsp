import("keyboard.lib");

seconds(x) = .005*pow(3000,knob(x));
signedKnob(x) = ma.signum(x)*knob(abs(x));
pressure(target) = p.midiPressure*sum(i,2,
    (p.ChannelPressureTarget(i+1)==target)*p.ChannelPressureRange(i+1));
// Allow half a float32 step at the upper end of the 128-position dial.
// Otherwise constant folding can drop a saved setting by one detent.
detent(x) = floor(steps(x)+2.0^-18)/127;
centered(curve,x) = select2(x==.5,curve(x),.5);

// In string impedance units, surface slip is free velocity minus load.
// Solve both friction slopes for load. A fall of 0.9 per unit of slip
// becomes 0.9/(1-0.9) = 9 per unit of free velocity after breakaway.
bowForce(free,normal,slipSpeed) = ma.signum(free)*max(0,min(grip,slip)) with {
    limit = normal+slipSpeed;
    grip = abs(free)*normal/limit;
    slip = normal-9*(abs(free)-limit);
};

// Parallel reflections with a diffuser and frequency-dependent absorption.
body(x) = select2(p.useBody,x,cos(mix)*x + sin(mix)*wet) with {
    mix = ma.PI/2*centered(detent,p.bodyMix);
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

// Contact parameters in units of string impedance and 48 kHz samples.
referenceRate = 48000.;
dt = referenceRate/ma.SR;
gravity = 6.14/referenceRate;
resistance(x) = .005*pow(100000,detent(x));
spring = 40/referenceRate;

// Quadratic contact in series with a spring and dashpot. x and z
// measure compression relative to static equilibrium. The pad starts
// loaded at note-on and returns uncompressed at note-off.
collide(inverseMass,k,drag,weight,gap,reach) = impactStep ~ (_,_,_) : !,!,!,_ with {
    picking = reach>0;
    impactStep(v0,x0,z0,enabled,hit,landing,speedIn,accel,left,right) =
        nextSpeed,nextTip,z+dt*(load-spring*z)*mobility,load with {
        restart = hit+landing;
        on = enabled*select2(picking,1,restart | (v0>0));
        v = on*select2(restart,v0,speedIn);
        x = on*select2(restart,x0,0-gap-landing*preload/k);
        z = on*select2(restart,z0,0-landing*weight/spring);
        mobility = 1/(drag+dt*spring);
        compliance = dt*(1+dt*inverseMass+mobility);
        relativeSpeed = v+dt*accel-left-right;
        free = x+dt*(relativeSpeed+spring*z*mobility);
        preload = sqrt(weight*k);
        compression = root(k*compliance,1+2*preload*compliance,free);
        pressure = compression*(k*compression+2*preload);
        touching = k*compression+preload>0;
        tip = select2(touching,free+weight*compliance,compression);

        // The pick slips off when the predicted relative travel
        // spans its reach. A released pick stays at rest until retriggered.
        travel = x+z+dt*relativeSpeed;
        engaged = 1-(picking & touching & (travel>=reach));
        load = on*engaged*select2(touching,0-weight,pressure);
        nextSpeed = engaged*(v+dt*(accel-load*inverseMass));
        // Recoil is already in the next velocity. Carry forward
        // only the deflection of the string and contact spring.
        nextTip = tip+dt*dt*inverseMass*load;
    };
};

// Two opposing springs stop the string. Solve the displacement at
// the nut implicitly, dropping either spring when contact breaks.
stoppedString(force,skin,fret,hit) = nut ~ _ : !,_ with {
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

// A smooth bipolar cycle with unity at a quarter turn.
lfoSine(phase) = (128./21)*x*(1-2*x^2)*(1-4*x^2) with { x = .5-ma.frac(phase); };

// A voice starts at middle C and remembers the last pitch it reached.
// Proportional mode scales the time constant with the square root of the interval.
slide(target,hit,reset,age) = step ~ (_,_) : !,_ with {
    step(origin,last) = start,pitch with {
        start = select2(hit,origin,select2(reset,last,target));
        distance = start-target;
        tau = p.slideTime*select2(p.proportional,1,sqrt(abs(distance)/12));
        pitch = target+distance*exp((0-age)/max(1/ma.SR,tau));
    };
};

voice(f,v,g) = output <: _,_ with {
    // Legato connects pitches, but each new key still excites the string.
    attack = g>g';
    hit = attack | (g & (f!=f'));
    started = max(g)~_;
    age = elapsed(hit);
    frame = int(age*ma.SR+.5);
    atTick(x) = ba.sAndH(frame%tickFrames==0,x);
    velocity = ba.sAndH(g,v);
    key = semitones(ba.sAndH(g,f));
    stretchedKey = key*p.tracking;
    keyOctaves = (key+9)/12;
    keyboard = min(1,max(-1,keyOctaves/4));
    // Use a repeatable stream per instrument. Advance at the event rate
    // so the same notes and LFO cycles get the same draws at either rate.
    nextDraw(x) = 1103515245*int(x)+12345;
    randomState(trigger,seed) = advance ~ _ with {
        advance(last) = select2(trigger,last,nextDraw(last+hit*seed));
    };
    signedDraw(state) = float(state)/2147483648.;
    // Seed from the incoming frequency in millihertz, independent of tuning.
    noteDraw = randomState(hit,p.stream+int(1000*f));
    vibratoDraw = nextDraw(noteDraw);
    // Delay and fade share a logarithmic clock, with zero bypassing the stage.
    vibSpeed = unit(p.vibratoSpeed+pressure(3));
    vibRate = (.25+9.75*centered(knob,vibSpeed))*vibratoError(signedDraw(vibratoDraw));
    sweep(x,start,range) = (x>0)*start*pow(range,knob(x));
    fade(start,span,delay,duration) = rise(age,sweep(delay,start,span),sweep(duration,start,span));
    vibDepth = sweep(unit(p.vibratoAmount+pressure(2)),.0024,2/.0024);
    // A free-running oscillator counts whole millisecond ticks from
    // the block boundary. A fading note starts the cycle on its trigger.
    lead = (p.vibratoFadeIn==0)*ba.sAndH(hit,tickStart);
    vibPhase = (age+(lead-1)/ma.SR)*vibRate;
    vibrato = p.useVibrato*fade(.05,100,p.vibratoDelay,p.vibratoFadeIn)
        *lfoSine(vibPhase)*(vibDepth+p.midiWheel*p.ModWheelTarget);
    // Keyboard Error detunes upward by up to 24 cents at full depth.
    scatter = .24*p.pitchError*abs(signedDraw(noteDraw));
    pitch = stretchedKey+9+p.tune+scatter;
    target = pitch*started;
    moving = p.slideTime>0;
    octaves = (select2(moving,pitch,slide(target,hit,attack*p.legato,age))+p.bend)/12;
    pitchRatio = octaveRatio(octaves);
    scale = octaveRatio(.1*octaves);
    bounded(r) = min(.47*ma.SR,middleC*r);
    hz = bounded(pitchRatio);
    // Keep the fixed part of the waveguide short enough for the higher
    // endpoint. The bridge supplies the remaining travel during a slide.
    destination = select2(moving,hz,bounded(octaveRatio((target+p.bend)/12)));
    anchorHz = select2(moving,hz,max(destination,ba.sAndH(hit,hz)));

    // Map the exciter controls to ratios about the physical midpoint.
    // Key tracking shifts the resting dial. Velocity scales each stroke.
    touch = (127*velocity-1)/126;
    played = (stretchedKey+9)/12;
    sensitivityAt(dial,m) = select2(m<0,1,-1)*.1*pow(160,dial(abs(m)));
    sensitivity = sensitivityAt(detent);
    depth(m) = sensitivity(m)*(m!=0);
    response(range,x,keyMod,velDepth) = pow(range,rest-.5)*octaveRatio(touch*velDepth) with {
        rest = unit(detent(x)+played*depth(keyMod)/ma.log2(range));
    };
    speed(range) = response(range,p.excitatorVelocity,p.excitatorVelocityKbdMod,depth(p.excitatorVelocityVelMod));
    stiffness(range) = response(range,p.excitatorStiffness,p.excitatorStiffnessKbdMod,depth(p.excitatorStiffnessVelMod));
    force(range,velDepth) = response(range,p.excitatorParameterX,p.excitatorParameterXKbdMod,velDepth);
    // Hammer mass truncates the depth and switches off at zero.
    // Pick reach and bow pressure keep the minimum positive depth.
    massDial(x) = floor(steps(x))/127;
    forceMod = p.excitatorParameterXVelMod;
    pressureRatio(range) = force(range,sensitivity(forceMod));

    reachAt(x) = .05*pow(10,detent(x));
    position(x,octaves,absolute) = min(.5,relative*select2(absolute,1,pitchRatio)) with {
        relative = min(.5,reachAt(x)*octaveRatio(octaves));
    };
    travelOctaves = touch*sensitivity(p.geoExcitatorVelMod)+keyOctaves*sensitivity(p.geoExcitatorKbdMod);
    point = position(p.geoExcitatorPosition,travelOctaves,p.geoExcitatorAbsolute);
    // Both damper position controls track pitch, even at fixed velocity.
    padTravel = keyOctaves*(sensitivity(p.geoDamperKbdMod)+sensitivity(p.geoDamperVelMod));
    stop = position(p.geoDamperPosition,padTravel,p.geoDamperAbsolute);

    fingerDepth(m) = ma.sinh(4.5*m)/ma.sinh(4.5);
    finger = unit(p.terminationFingerForce+keyboard*fingerDepth(p.terminationFingerForceKbdMod)
                 +velocity*fingerDepth(p.terminationFingerForceVelMod));
    dial(x,k) = detent(unit(x+keyboard*k));

    gated = p.useDamper*p.damperGated;
    offAge = elapsed(g);
    // One round trip through the string. A first-order allpass models
    // stiffness. A low-pass removes more energy from the upper modes.
    // Strike and damper return each capture the current string decay.
    decay = ba.sAndH(hit | (g<g'), p.stringDecay);
    // These two keyboard depths change the time and frequency ratios per
    // octave, not the dial positions. Zero is the +0.1 end of the taper.
    tracked(x,k) = pow(1000,detent(x))*octaveRatio(max(-24,min(24,played*(sensitivity(k)-.1))));
    heldLoss = p.stringLoss/(scale*tracked(decay,p.stringDecayKbdMod));
    // At key-up the string changes its round-trip gain over 10 ms.
    releaseLoss = heldLoss*pow(1000,detent(p.stringDecayRatio))*(p.stringDecayRatio>0);
    blend = unit(offAge/.01);
    reflection = sqrt((1-blend)*exp(0-heldLoss/destination)+blend*exp(0-releaseLoss/destination));
    // Give moving contacts a smooth release with a finite endpoint.
    tail = max(0,1-(offAge/p.maxRelease)^4)^18;
    inharmonicity = unit(centered(detent,p.stringInharmonicity)+pressure(5));
    bend = 1+20*(.001+.999*inharmonicity)/pitchRatio;
    cutoffHz = 200*scale*tracked(p.stringDamping,p.stringDampingKbdMod);
    pole = ma.SR/(ma.PI*cutoffHz);
    clampForce = .032*scale*pow(10000,detent(finger));
    support(x) = sqrt(.011*pitchRatio*pow(1e9,detent(x)-.5));
    skin = support(p.terminationFingerStiffness);
    fret = support(p.terminationFretStiffness);

    // The bow starts at the saved speed, then follows the played stroke.
    exciter(0) = bow with {
        normal = 1.5625/sqrt(500)*pressureRatio(500);
        initial = .0625*pow(10000,detent(p.excitatorVelocity)-.5);
        drawing = select2(frame>=tickFrames,initial,.0625*scale*speed(10000));
        bow(left,right) = p.useExcitator*g*bowForce(drawing-left-right,normal,.00625*scale*stiffness(100));
    };
    // The pick travels at fixed speed until it slips off. The hammer
    // recoils under load and can strike again after key-up in bounce mode.
    felt = (8e6/(referenceRate*referenceRate))*scale*max(.0001,min(10000,stiffness(1e8)));
    exciter(3) = collide(0,felt,drag,0,3,reach)(p.useExcitator*g,hit,0,pickSpeed,0) with {
        reach = 30*max(.1,min(10,pressureRatio(100)));
        pickSpeed = .00625*scale*max(1,sqrt(500)*speed(500));
        drag = .5*pow(1e6,detent(p.excitatorDamping)-.5);
    };
    hammerSpeed = .625*scale;
    exciter(mode) = collide(1/mass,felt,resistance(p.excitatorDamping),0,3,0)
        (active,hit,0,hammerSpeed*speed(10000),gravity*(2*g*bounce-1)*active) with {
        bounce = mode==2;
        active = p.useExcitator*select2(bounce,g,started);
        mass = 8*force(1000,sensitivityAt(massDial,forceMod)*(forceMod!=0));
    };

    // The pad starts in equilibrium against the string.
    padGravity = gravity*scale;
    padMass = 2.4*pow(5000,dial(p.damperMass,p.damperMassKbdMod));
    padFelt = .035*pow(1e8,dial(p.damperStiffness,p.damperStiffnessKbdMod)-.5)/scale;
    padSpeed = hammerSpeed*pow(10000,dial(p.damperVelocity,p.damperVelocityKbdMod)-.5);
    landing = gated*(g<g');
    lifting = gated*g;
    // Gravity is already balanced by the static load. Reverse its
    // direction during lift by subtracting twice that acceleration.
    damper = collide(1/padMass,padFelt,resistance(p.damperDamping),padMass*padGravity,0,0)
        (p.useDamper,hit,landing,(landing-lifting)*padSpeed,0-2*lifting*padGravity);

    // Each contact launches the same velocity change in both directions.
    junction(contact,left,right) = load+right,load+left,load with { load = contact(left,right); };

    // A repeated strike adds energy to the ringing string. Only a change
    // of key invalidates waves still travelling along the previous string.
    stringAge = elapsed(key!=key');
    delay(d) = de.delay(8192,n) : *(stringAge*ma.SR>=n)
        with { n = min(8192,max(0,int(d))); };
    // Unison keeps the first string at the played pitch.
    waveguide(i) = step ~ (front,back) : !,!,_ : *(.92) with {
        detune = min(.47*ma.SR/hz,ratio(i*(p.spread+pressure(4))));
        period = ma.SR/(anchorHz*detune);
        // Subtract the phase delay of the bridge filters at the fundamental.
        u = tan(ma.PI*min(.49,detune*anchorHz/ma.SR));
        phaseDelay = (atan(bend*u)+.5*atan(pole*u))/ma.PI;
        frames = max(6,period*(1-phaseDelay));
        // Reserve the minimum bridge delay, then round each contact once.
        // The five interpolation taps span delays from 1.5 to 2.5 samples.
        bridgeDelay = 1.5;
        length = frames-bridgeDelay;
        halfString = .5*length;
        distance(x) = max(1,floor(halfString*x));
        segment = distance(max(.025,point));
        far = 2*(floor(halfString)-segment);
        // Vibrato moves the bridge. Leave the contacts and the return
        // path fixed, and keep enough travel for the five interpolation taps.
        motion = period*(select2(moving,1,anchorHz/hz)/octaveRatio(vibrato/12)-1);
        // The bridge takes the fractional remainder of both half strings.
        outward = max(0,segment+fmod(length,2)+motion);
        toBridge = floor(outward);
        padLength = max(1,min(far-2,2*distance(max(.01,stop))));
        span = .5*(far-padLength);

        crossing = junction(damper) ~ (delay(padLength-1) : *(-1)) : !,_,_;
        branches(a,b) = (a,b,crossing(delay(span,b))) : routeWaves;
        routeWaves(a,b,returning,load) = a,select2(p.useDamper,b,returning),readout(a,b,load);

        // The bridge filter acts on the outward wave. Each reflection
        // absorbs half the round-trip loss.
        bridge(x) = de.fdelay4(8,bridgeDelay+fmod(outward,1),x) : lowpass(pole) : allpass(bend);
        supportFilter(x) = select2(p.useTermination,x,stoppedString(clampForce,skin,fret,hit,x));
        // The feedback connection accounts for one sample on each leg.
        front = delay(toBridge+segment-1) : bridge : *(reflection) : *(-1);
        back(x) = select2(p.useDamper,0-delay(far-1,x),delay(span-1,x)) : supportFilter : *(reflection);
        step = junction(exciter(p.excitation)) : _,_,! : branches;
        tapFrames = distance(reachAt(p.pickupPosition));
        // The pickup senses the direct wave and its inverted reflection.
        // Only the bridge path passes through the loss filter.
        pickupAt(distance,x) = delay(abs(distance-tapFrames),x)-delay(distance+tapFrames,x);
        readout(a,b,force) = select2(p.usePickup,bridge(delay(toBridge,a)),
            pickupAt(.5*far,b)+pickupAt(.5*padLength,force));
    };

    vibration = sum(i,p.unison,waveguide(i) : unisonDelay(i));
    // Remove DC before the moving filter so cutoff changes don't excite it.
    strings = started*tail*max(p.useExcitator,gated)*vibration : fi.highpass(1,20);

    lfoHz = p.lfoRate*pow(2,6*pressure(6));
    // Measured from the slope changes of the interpolated random LFO.
    cycle = os.hsp_phasor(1,lfoHz,frame<=int(.0007*ma.SR+.5),0);
    // Synced oscillators start slightly ahead and settle onto the beat
    // over their first cycle. The initial lead varies with note placement.
    leadIn = p.lfoSync*min(age,.003)*p.lfoRate*unit(1-age*p.lfoRate);
    phase = ma.frac(cycle+leadIn);
    tick = (cycle<cycle') | hit;
    // Hold the first value for one cycle before interpolating to the next.
    held = signedDraw(randomState(tick,vibratoDraw));
    previous = ba.sAndH(tick,select2(hit,held',held));
    lfo = p.useLFO*fade(.2,25,p.lfoDelay,p.lfoFade)*ba.selectn(5,p.lfoWave,
        (lfoSine(phase),4*abs(phase-.5)-1,2*(phase<.5)-1,held,
         previous+cycle*(held-previous)));
    // Velocity modulates envelope time and peak in opposite directions.
    velocityOctaves = 4*(127*velocity-64)/63;
    velocityDepth(x) = centered(knob,x)*velocityOctaves;
    attackTime = seconds(p.filterEnvelopeAttack)*pow(2,0-velocityDepth(p.envAttackMod));
    envelope = p.useFilterEnvelope*pow(2,velocityDepth(p.envAmpMod))*en.adsr(
        attackTime,seconds(p.filterEnvelopeDecay),knob(p.filterEnvelopeSustain),seconds(p.filterEnvelopeRelease),g);
    // The ADSR counts through the current sample. Read its value at the
    // start of the tick, with zero left over from the previous attack.
    env = (1-attack)*envelope';
    tracking = (key+p.tune+9)/12;
    // Hold the filter coefficients for one control interval, starting at note-on.
    modulate(curve,target,base,k,l,e) = atTick(curve(knob(base)+pressure(target),
        tracking,signedKnob(k),lfo,signedKnob(l)+pressure(target+1),env,signedKnob(e)+pressure(target+2)));
    cutoff = modulate(modCutoff,7,p.filterCutoffFrequency,p.filterCutoffFrequencyKbdMod,
        p.filterCutoffFrequencyLFOMod,p.filterCutoffFrequencyEnvMod);
    res = modulate(modResonance,10,p.filterQFactor,p.filterQFactorKbdMod,
        p.filterQFactorLFOMod,p.filterQFactorEnvMod);
    filter = voiceFilter(p.filterMode,p.filterFloor,.495*ma.SR,min(1,cutoff),res);
    filtered = select2(p.useFilter,strings,filter(strings));
    // Live saves the master level as BodyLevel even with the body disabled.
    gain = 5*knob(p.bodyLevel)^2*max(0,1+pressure(1));
    // Driven strikes can exceed unity. Live approaches a four-unit rail.
    saturate(x) = dry+3*ma.tanh((x-dry)/3) with { dry = max(-1,min(1,x)); };
    output = filtered : body : *(gain) : saturate;
};
