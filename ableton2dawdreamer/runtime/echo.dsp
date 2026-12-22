import("stdfaust.lib");
bypass = library("effect_bypass.lib");
tape = library("delay_clock.lib");

active = bypass.wetMix(nentry("active",1,0,1,1),0);
mode = nentry("mode",0,0,2,1);
ping = mode==1;
ms = mode==2;
linked = checkbox("linked");
beat = hslider("beat_seconds",.5,.01,10,.000001);
repitch = checkbox("repitch");
smoothing = hslider("smoothing",.4,.0099999,1,.000001);
feedback = hslider("feedback",0,0,1.5,.00001)*(1-2*checkbox("invert"));
inputGain = ba.db2linear(hslider("input_db",0,-40,40,.001));
output = hslider("output_gain",1,0,4,.00001);
clipDry = checkbox("clip_dry");
width = hslider("width",1,0,2,.00001);
wet = hslider("wet",.5,0,1,.00001);
mixMode = nentry("mix_mode",0,0,2,1);
position = ba.if(mixMode==2,.5-.5*cos(ma.PI*wet),wet);
dryGain = ba.if(mixMode==0,1-wet,cos(position*ma.PI*.5)*(wet<1));
wetGain = ba.if(mixMode==0,wet,sin(position*ma.PI*.5));

// Linking copies the grid or free time. Each head retains its own offset.
headTime(i) = (1+hslider("offset%i",0,-.330001,.330001,.000001))*ba.if(linked,time(0),time(i));
time(i) = ba.if(checkbox("sync%i"),beats*beat,free) with {
    free = hslider("seconds%i",.25,.001,2.5,.000001);
    straight = 4*pow(2,nentry("division%i",-3,-6,0,1));
    sixteenths = nentry("sixteenths%i",3,1,16,1);
    beats = ba.selectn(4,nentry("grid%i",0,0,3,1),(straight,straight*2/3,straight*1.5,sixteenths*.25));
};

division = ba.selectn(22,nentry("lfo_division",12,0,21,1),
    (32,24,16,12,8,6,4,3,2,1.5,4./3,1.25,1,.75,2./3,.5,1./3,.25,1./6,.125,1./12,.0625));
waiting = checkbox("clock_reset");
preroll = int(nentry("preroll_frames",0,0,8192,1));
synced = checkbox("sync_lfo");
rate = ba.if(synced,1/(beat*division),hslider("rate_hz",1,.01,40.001,.00001));
// The free LFO follows the local motor. Synced phase follows song position.
restart = (waiting' > waiting) | ((ba.time==0) & (preroll>0));
phase = os.hsp_phasor(1,rate,restart,ba.if(synced,ba.time,preroll)*rate/ma.SR);
phaseOffset = hslider("phase",0,0,180,.001)/360;
shape = nentry("waveform",0,0,5,1);
envMix = hslider("envelope",0,0,1,.00001);
modulation(c,env) = (1-envMix)*wave+envMix*env with {
    p = ma.frac(phase+c*phaseOffset);
    hold = no.noise_env(381+c).noise : ba.sAndH((p<p')|(ba.time==0));
    saw = 2*ma.frac(p+.5)-1;
    wave = ba.selectn(6,shape,(sin(2*ma.PI*p),1-4*abs(ma.frac(p+.25)-.5),
        saw,0-saw,2*(p<.5)-1,hold)) : *(1-waiting) : si.smooth(ba.tau2pole(1/(2*ma.PI*30)));
};
timeDepth = pow(hslider("time_amount",0,0,1,.00001),3)*(1+3*checkbox("times_four"));
wowDepth = checkbox("wobble")*pow(hslider("wobble_amount",0,0,1,.00001),3);
character = hslider("wobble_type",.5,0,1,.00001);
// Wobble varies the tape speed for both heads. Represent each of the
// four measured motor cycles by its dominant harmonics in octaves.
profile(0) = -.0034 + partials(
    (1,2,3,4,5,6,8,9,10,11,12,14,15,16,19,23),
    (.2100,.0499,.2844,.1638,.0902,.0675,.0353,.0301,.0420,.0178,.0170,.0204,.0235,.0161,.0166,.0210),
    (-1.0746,1.2571,.5941,1.7994,-.0431,-2.2103,-3.0773,2.1234,-2.1272,-2.9007,-1.4784,-.7059,-1.1438,-.8415,.5736,1.8445));
profile(1) = -.0104 + partials(
    (1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,17),
    (.2132,.1778,.2354,.2071,.1741,.1394,.0671,.0440,.0471,.0293,.0478,.0439,.0392,.0436,.0461,.0400),
    (-.6669,1.7439,-2.3735,-.1696,1.9699,-2.3566,-.7674,.1570,2.1100,-2.3281,-.3379,2.5875,-1.7583,.1994,-2.9098,-.5187));
profile(2) = -.0044 + partials(
    (1,2,3,5,6,7,10,12,13,14,16,17,18,20,24,34),
    (.1505,.0323,.0669,.0370,.1060,.0650,.2502,.0630,.0756,.1676,.1278,.1002,.0868,.0900,.1134,.1338),
    (-2.6208,2.0908,-.7181,.6779,1.8399,-.3437,1.5398,-1.6678,1.9689,.4390,1.7035,-2.0927,2.7338,2.6493,2.8160,-1.2555));
profile(3) = .0035 + partials(
    (1,2,3,4,6,8,9,12,21,24,27,33,36,49,50,51),
    (.0178,.0118,.0248,.0128,.0330,.0160,.0409,.0299,.0351,.0439,.0394,.0673,.0485,.0637,.0655,.0688),
    (.1724,2.0707,-1.2990,-.8165,-2.7558,1.4322,1.2603,-3.0194,.8922,-.1515,-1.8607,3.1227,-1.1128,1.5230,-2.6486,2.2061));
tableSize = 4096;
partials(freq,amp,angle) = sum(i,16,harmonic(ba.take(i+1,freq),ba.take(i+1,amp),ba.take(i+1,angle))) with {
    harmonic(n,a,p) = a*cos(n*(2*ma.PI*ba.time/tableSize)+p);
};
wow = sum(i,4,weight(i)*rdtable(tableSize,profile(i),position)) with {
    weight(i) = cos(.5*ma.PI*min(1,abs(3*character-i)));
    cycle = int(3.84*ma.SR+.5);
    tick = (+(1-waiting) : %(cycle)) ~ _;
    position = int(float(tableSize)*((tick+preroll)%cycle)/cycle);
};

filterOn = checkbox("filter_on");
filterDepth = hslider("filter_amount",0,0,1,.00001);
hp = hslider("highpass_hz",50,20,20000.11,.001);
lp = hslider("lowpass_hz",8000,20,20000.11,.001);
hpRes = hslider("highpass_res",0,0,.3,.00001);
lpRes = hslider("lowpass_res",0,0,.3,.00001);

// Both 12 dB/octave filters tap stage two of a four-stage ladder.
// Solve the feedback from stage four in the current sample.
ladder(high,hz,res) = step ~ si.bus(4) : !,!,!,!,_ with {
    g = tan(ma.PI*hz/ma.SR);
    step(s,t,u,v,x) = update(s,input),update(t,one),update(u,two),update(v,three),two with {
        // Large signals damp the resonance and lower the low-pass cutoff.
        drive = 1+.125*(x*x+s*s+t*t);
        G = g/(g+ba.if(high,1,drive));
        feed = ba.if(high,1-G,G);
        // Each stage is affine in its input for the current sample.
        pole(a,z) = feed*a+ba.if(high,G-1,1-G)*z;
        update(z,a) = 2*(G*a+(1-G)*z)-z;
        k = 2.3*res/((1-.45*res)*drive);
        history = pole(pole(pole(pole(0,s),t),u),v);
        input = ((1+k)*x-k*history)/(1+k*pow(feed,4));
        one = pole(input,s);
        two = pole(one,t);
        three = pole(two,u);
    };
};

// Bound the peak of H²(1+k)/(1+kH⁴) for a single pole H and r in [0,.3].
// Keep at least 5% decay per pass unless the user asks for longer repeats.
peak(r) = 1+6.8*r*r;
bandGain = .99;
loopGain = abs(feedback)*bandGain*peak(hpRes)*peak(lpRes);
loopTrim = ba.if(filterOn,1/max(1,loopGain/max(.95,abs(feedback))),1);
band(mod,x) = ba.if(filterOn,filtered,x) with {
    cutoff(f) = min(.49*ma.SR,max(20,f*pow(2,4*mod*pow(filterDepth,3))));
    filtered = bandGain*x/sqrt(1+.06*x*x) : ladder(1,cutoff(hp),hpRes) : ladder(0,cutoff(lp),lpRes);
};

bounded(d) = min(tape.capacity-4,max(1,d));
// Compute both tape positions outside the audio feedback loop.
head(base,mod) = positionAt(first),positionAt(current),blend,mod with {
    initial = base : ba.sAndH(ba.time==0);
    smooth = initial+((base-initial) : si.smooth(ba.tau2pole(.2*smoothing)));
    octaves = timeDepth*mod + wowDepth*wow;
    drift = tape.readTime(bounded,timeDepth+2*wowDepth,octaves,base)-base;
    positionAt(t) = bounded(t+drift-1);
    period = int(.025*ma.SR);
    age = ba.time%period;
    blend = ba.if(repitch,0,age/float(period));
    current = base : ba.sAndH(age==0);
    prior = current' : ba.sAndH(age==0);
    first = ba.if(repitch,smooth,ba.if(ba.time<period,current,prior));
};

room = hslider("reverb",0,0,1,.00001);
decay = hslider("decay",.5,0,1,.00001);
location = nentry("location",1,0,2,1);

// Dattorro plate. Delay lengths are specified at the original 29.761 kHz.
// Two interlocked tanks feed the taps for each stereo projection.
frames(n) = max(1,int(n*ma.SR/29761+.5));
ap(n,g) = fi.allpass_comb(1024,frames(n),g);
retain = .995*decay;
plate(c,x,y) = excitation <: (tank ~ ro.cross(2)) : !,!,+ with {
    crossfeed = .5*(1-sqrt(.5));
    excitation = room*.6*((1-crossfeed)*x+crossfeed*y)
        : @(max(0,int(.01*ma.SR)-1)) : fi.tf1(.796,.0976,0-.1064)
        : ap(142,.75) : ap(107,.75) : ap(379,.625) : ap(277,.625);
    tank(a,b,u,v) = branch(0,a+u),branch(1,b+v) : _,ro.cross(2),_;
    branch(i,in) = retain*(out @ (len(3720,3163)-1)),early+late with {
        choose(a,b) = ba.if(i,b,a);
        len(a,b) = frames(choose(a,b));
        // Modulate the diffuser with a fractional allpass delay so its
        // interpolation does not progressively darken the tail.
        lag = (choose(672,908)+8*(1+os.hs_oscsin(choose(.07,.1),waiting)))*ma.SR/29761;
        whole = int(lag-.3);
        delta = lag-whole;
        eta = (1-delta)/(1+delta);
        diffuse = in : (+ : de.delay(2048,whole-1) : fi.tf1(eta,1,eta)) ~ *(.7) : mem;
        first = diffuse-.7*(in+.7*diffuse);
        second = first : @(len(4453,4217)) : fi.tf1(.715,.135,0-.15) : *(retain);
        state = second : (+) ~ (@(len(1800,2656)-1) : *(-.5));
        out = .5*state+(state @ len(1800,2656));
        early = ba.if(i==c,0-(first @ len(1990,2111)),
                       (first @ len(353,266))+(first @ len(3627,2974)));
        late = ba.if(i==c,0-(state @ len(187,335))-(out @ len(1066,121)),
                      0-(state @ len(1228,1913))+(out @ len(2673,1996)));
    };
};

noiseLevel = checkbox("noise")*hslider("noise_amount",0,0,1,.00001);
colour = hslider("noise_type",.5,0,1,.00001);
hiss(c) = noiseLevel*noiseLevel*.037*(no.noise_env(101+c).noise : fi.lowpass(1,800+13000*colour));
clip(x) = 1.44*ma.tanh(x*(1+.104*x*x)/(1.44*(1+.1295*x*x)));

gate = checkbox("gate");
gateThreshold = ba.db2linear(hslider("gate_db",-30,-60,0,.001));
gateRelease = hslider("gate_release",.05,.0001,3,.000001);
duck = checkbox("duck");
duckThreshold = ba.db2linear(hslider("duck_db",-30,-60,0,.001));
duckRelease = hslider("duck_release",.1,.02,1.5,.000001);

process(l,r) = inputL,inputR,heads(0),heads(1) : (loop ~ sends) : !,!,!,!,mem,mem : decode with {
    detector = max(abs(l),abs(r));
    opened = (detector>gateThreshold) : an.amp_follower_ar(.001,gateRelease);
    gain = inputGain*ba.if(gate,opened,1);
    attenuation = max(0,1-sqrt(2)*duckThreshold/max(.000001,detector));
    reduction = 1-duck*an.amp_follower_ar(.001,duckRelease,attenuation);
    env = min(1,an.amp_follower_ar(.01,.15,detector));
    inputL = gain*ba.selectn(3,mode,(l,(l+r)/sqrt(2),.5*(l+r)));
    inputR = gain*ba.selectn(3,mode,(r,0,.5*(l-r)));
    sends(a,b,u,v) = feedback*ba.if(ping,feedback*b,a),ba.if(ping,a,feedback*b),u,v;
    heads(c) = head(headTime(c)*ma.SR,modulation(c,env));
    loop(a,b,u,v,x,y) = path(0,a,x,u),path(1,b,y,v) : pair with {
        pair(l,r) = send(l,u),send(r,v),plate(0,p,q),plate(1,q,p),wetTap(l,u),wetTap(r,v) with {
            p = ba.if(location==0,x,l);
            q = ba.if(location==0,y,r);
        };
    };
    wetTap(tap,late) = ba.if(location==0,tap,tap+late);
    // Only the Feedback position recirculates reflections. Limit that
    // extra path as either the plate or the delay approaches unity gain.
    limit = min(1,.2*(1-retain)*max(0,1-abs(feedback))/max(.000001,room*abs(feedback)));
    send(tap,late) = loopTrim*ba.if(location==2,tap+limit*late,tap);
    path(c,prev,x,late) = read with {
        read(first,current,mix,mod) = band(mod,it.interpolate_linear(mix,tap(first),tap(current)));
        tap(d) = de.fdelay3(tape.capacity,d,write);
        write = clip(x+prev+hiss(c)+ba.if(location==0,late,0));
    };
    decode(a,b) = blend(l,mid+side),blend(r,mid-side) with {
        mid = ba.if(ms,a,.5*(a+b));
        side = width*ba.if(ms,b,.5*(a-b));
    };
    blend(x,y) = (1-active)*x+active*output*(dryGain*ba.if(clipDry,clip(inputGain*x),x)+wetGain*reduction*y);
};
