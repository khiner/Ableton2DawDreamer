import("stdfaust.lib");

// A struck fork moves through the pickup field. Its displacement determines
// the local field gradient, and its velocity induces the pickup voltage.
voice(freq, gain, gate) = out <: _,_ with {
    unit(x) = min(1,max(0,x));
    bipolar(x) = 2*x-1;
    hit = gate>gate';
    lift = gate<gate';
    started = max(gate)~_;
    age(trigger) = ((+(1)*(1-trigger))~_)/ma.SR;
    time = age(hit);
    off = age(lift);
    velocity = ba.sAndH(gate,gain);
    key = 12*log(max(1,ba.sAndH(gate,freq))/261.625565)/log(2)+p.transpose;
    // The measured fork tuning runs slightly sharp towards the top of each octave.
    octave = key/12 - floor(key/12);
    tuning = .12*octave*octave*octave*(1-octave);
    pitch = key + tuning + p.keyboardFineTune-.5 + .071*(1-2*p.keyboardStretch)
            + p.bend;
    hz = min(.48*ma.SR,261.625565*pow(2,pitch/12));
    ratio = max(.125,hz/261.625565);
    keyboard = min(1,max(-1,key/48));
    keyScale(amount,knob) = amount*keyboard*bipolar(knob);
    depth = bipolar(p.malletStiffnessVelocity);
    stiffness = p.malletStiffness + keyScale(.4,p.malletStiffnessKeyboard)
                - .38*(velocity-.3)*depth*(1+.6*depth)*(.9+.2*p.malletStiffness);
    force = (p.malletForceStrength+.015)*pow(2,keyScale(4.7,p.malletForceKeyboard)
                                            + 5.6*(velocity-.28)*bipolar(p.malletForceVelocity));
    // Contact efficiency falls off for both a soft and a very stiff hammer.
    contact = exp(0-14*pow(stiffness-.53-.06*velocity,2));
    impact = 2.45*ma.tanh(3*(stiffness-.5)) - .75*velocity;
    angle(f) = 2*ma.PI*os.hsp_phasor(1,f,hit,0);
    phase = angle(hz) + ba.sAndH(hit,impact);
    strike = force*contact*pow(velocity,1.55)*(.95+2.4*pow(velocity-.65,2));
    pressure = strike*pow(2,4.1*(p.pickupAmpIn-.5));
    loss = ratio*(.74*pow(100,.5-p.forkToneBarDecay)
                 + (1-gate)*46*pow(32,.5-p.forkReleaseTime));
    decay(rate) = exp(0-((+(rate/ma.SR)*(1-hit))~_));
    tone = pow(2,5*(p.forkToneBarVolume-.5))*decay(loss);
    tine = p.forkTineVolume*pow(2,keyScale(2,p.forkTineKeyboardScaling))
          *decay(loss+45*pow(20,.5-p.forkTineDecay));
    upper(n) = (n*hz<.46*ma.SR)*sin(angle(n*hz));
    overtone = (1-p.forkTineColor)*upper(6.27)+p.forkTineColor*upper(17.55);
    // Pickup geometry is in units of the pole spacing.
    model(a,b) = select2(p.pickupModel,a,b);
    distance = pow(2,4.15*(p.pickupDistance-.5));
    // Zero centers the pole. The remaining travel spans 40 dB of offset.
    symmetry = p.pickupSymmetry;
    offset = (symmetry>0)*model(.18,.5)*pow(100,symmetry-.5);
    motion = 3.5*pressure/pow(ratio,1.02);
    // The magnetic displacement trails the moving fork.
    lag = model(atan(2*ma.PI*hz*.00015),0);
    excursion = motion*(tone*sin(phase-lag)+.09*tine*overtone);
    speed = motion*(tone*cos(phase)+.55*tine*overtone);
    // Limit travel across the pole at large excursions without clipping
    // the velocity that drives the pickup voltage.
    span = 1.5*sqrt(distance);
    travel = model(span*ma.tanh(pow(ratio,.15)*excursion/span),1.45*excursion);
    position = (offset+travel)/distance;
    // The two pickups differ most at large offsets. The first retains a
    // broad, saturating response beyond the narrow central field.
    field = position/pow(1+position*position,model(1.13,1.46))
            + model(.088,.0002)*position/sqrt(1+.002*position*position);
    voltage = unit(time*2000)*model(.229,.187)
              *pow(ratio,model(1.4,1.5))*speed*field;
    noiseAt(toneControl) = no.noise : fi.lowpass(2,300*pow(35,toneControl));
    hammer = p.malletNoiseAmount*pow(2,keyboard*bipolar(p.malletNoiseKeyboardScaling))
            *noiseAt(p.malletNoisePitch)*exp((0-time)*300*pow(100,.5-p.malletNoiseDecay));
    damper = p.damperAmount*noiseAt(p.damperTone)
            *((1-p.damperBalance)*exp(0-100*time)+p.damperBalance*(1-gate)*exp(0-80*off));
    // Pickup gain is linear in dB above the silent minimum.
    outputDb = min(30*(p.pickupAmpOut-.5),29.53*(p.pickupAmpOut-.5));
    amp = pow(2*p.volume,2)*(p.pickupAmpOut>0)*ba.db2linear(outputDb)
         *pow(2,keyScale(6,p.pickupAmpKeyboardScaling));
    pickup = model(voltage : fi.highpass(1,35),voltage);
    out = started*amp*(pickup + .25*velocity*(hammer+damper));
};
