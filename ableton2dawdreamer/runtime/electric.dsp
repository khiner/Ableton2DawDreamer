import("physical.lib");

// A struck fork moves through the pickup field. Its displacement determines
// the local field gradient, and its velocity induces the pickup voltage.
voice(freq, gain, gate) = out <: _,_ with {
    bipolar(x) = 2*x-1;
    hit = gate>gate';
    started = max(gate)~_;
    time = elapsed(hit);
    off = elapsed(gate<gate');
    velocity = ba.sAndH(gate,gain);
    key = keyFromC(ba.sAndH(gate,freq))+p.transpose;
    trim = p.keyboardFineTune-.5 + .071*(1-2*p.keyboardStretch) + p.bend;
    hz = min(.48*ma.SR,frequency(key)*ratio(trim));
    pitchRatio = max(.125,hz/midiC);
    keyboard = min(1,max(-1,key/48));
    keyScale(amount,knob) = amount*keyboard*bipolar(knob);

    depth = bipolar(p.malletStiffnessVelocity);
    stiffness = p.malletStiffness + keyScale(.4,p.malletStiffnessKeyboard)
                - .38*(velocity-.3)*depth*(1+.6*depth)*(.9+.2*p.malletStiffness);
    force = (p.malletForceStrength+.02)*pow(2,keyScale(4.7,p.malletForceKeyboard)
                                            + 5.6*(velocity-.28)*bipolar(p.malletForceVelocity));

    // A softer contact takes longer to peak. Detuning from the best
    // coupling changes both the strike level and the phase of the fork.
    contact = stiffness-.6+.105*(1-velocity);
    level = 21*(velocity-1) - 32*log(1+5*contact*contact);
    impact = .12 + 1.2*atan(5.25*contact) - .16*exp(0-4.75*contact);
    angle(f) = 2*ma.PI*os.hsp_phasor(1,f,hit,0);
    phase = angle(hz) + ba.sAndH(hit,impact);
    pressure = force*ba.db2linear(level + 24*(p.pickupAmpIn-.5));
    loss = pitchRatio*(.74*pow(100,.5-p.forkToneBarDecay)
                 + (1-gate)*46*pow(32,.5-p.forkReleaseTime));
    decay(rate) = exp(0-((+(rate/ma.SR)*(1-hit))~_));
    tone = ba.db2linear(28*(p.forkToneBarVolume-.5))*decay(loss);
    tine = p.forkTineVolume*pow(2,keyScale(2,p.forkTineKeyboardScaling))
          *decay(loss+45*pow(20,.5-p.forkTineDecay));
    upper(n) = (n*hz<.46*ma.SR)*sin(angle(n*hz));
    overtone = (1-p.forkTineColor)*upper(6.27)+p.forkTineColor*upper(17.55);

    // Pickup geometry is in units of the pole spacing.
    model(a,b) = select2(p.pickupModel,a,b);
    distance = exp(2.85*(p.pickupDistance-.5));
    symmetry = p.pickupSymmetry;
    offset = (symmetry>0)*model(.22,.52)*pow(100,symmetry-.5);
    // Integrate fork speed to displacement at the midpoint of the sample.
    // The first pickup also lags the fork by a single pole near 650 Hz.
    motion = pressure*pow(pitchRatio,.39);
    lag = model(atan(.4*pitchRatio),0)-ma.PI*hz/ma.SR;
    scale = motion*model(5.9*cos(lag),6.15)/pitchRatio;
    speed = motion*(tone*cos(phase)+.55*tine*overtone);
    travel = scale*(tone*sin(phase-lag)+.09*tine*overtone);
    // Split the lagged response into motion along the pole and a
    // quadrature component. Limit their combined excursion together.
    quadrature = scale*tone*model(.5*sin(lag),0);
    extent = (travel*travel+quadrature*quadrature)/(1.65*1.65);
    coupling = model(1/sqrt(sqrt(1+extent*extent)),1);
    position = (offset+model(.86,1)*coupling*travel)/distance;
    gradient = 1/pow(1+position*position,model(.885,1.45));
    induction = speed*(offset+coupling*travel);
    field = induction*(gradient+model(.028,0))+coupling*quadrature*motion*tone*gradient;
    voltage = unit(time*2000)*model(.855,.79)*field/distance;

    noiseAt(toneControl) = no.noise : fi.lowpass(2,300*pow(35,toneControl));
    hammer = p.malletNoiseAmount*pow(2,keyScale(1,p.malletNoiseKeyboardScaling))
            *noiseAt(p.malletNoisePitch)*exp((0-time)*300*pow(100,.5-p.malletNoiseDecay));
    damper = p.damperAmount*noiseAt(p.damperTone)
            *((1-p.damperBalance)*exp(0-100*time)+p.damperBalance*(1-gate)*exp(0-80*off));

    // Pickup gain is linear in dB above the silent minimum.
    outputDb = min(30*(p.pickupAmpOut-.5),29.53*(p.pickupAmpOut-.5));
    amp = pow(2*p.volume,2)*(p.pickupAmpOut>0)*ba.db2linear(outputDb)
         *pow(2,keyScale(6,p.pickupAmpKeyboardScaling));
    pickup = model(voltage : fi.highpass(1,12),voltage);
    out = started*amp*(pickup + .25*velocity*(hammer+damper));
};
