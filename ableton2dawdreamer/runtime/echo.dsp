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

// The offset also applies to unsynced times.
time(i) = (1+offset)*ba.if(checkbox("sync%i"),beats*beat,free) with {
    offset = hslider("offset%i",0,-.330001,.330001,.000001);
    free = hslider("seconds%i",.25,.001,2.5,.000001);
    straight = 4*pow(2,nentry("division%i",-3,-6,0,1));
    sixteenths = nentry("sixteenths%i",3,1,16,1);
    beats = ba.selectn(4,nentry("grid%i",0,0,3,1),(straight,straight*2/3,straight*1.5,sixteenths*.25));
};

division = ba.selectn(22,nentry("lfo_division",12,0,21,1),
    (32,24,16,12,8,6,4,3,2,1.5,4./3,1.25,1,.75,2./3,.5,1./3,.25,1./6,.125,1./12,.0625));
waiting = checkbox("clock_reset");
synced = checkbox("sync_lfo");
rate = ba.if(synced,1/(beat*division),hslider("rate_hz",1,.01,40.001,.00001));
phase = os.hsp_phasor(1,rate,waiting' > waiting,synced*ba.time*rate/ma.SR);
phaseOffset = hslider("phase",0,0,180,.001)/360;
shape = nentry("waveform",0,0,5,1);
envMix = hslider("envelope",0,0,1,.00001);
modulation(c,env) = (1-envMix)*wave+envMix*env with {
    p = ma.frac(phase+c*phaseOffset);
    hold = no.noise_env(381+c).noise : ba.sAndH((p<p')|(ba.time==0));
    wave = ba.selectn(6,shape,(sin(2*ma.PI*p),1-4*abs(ma.frac(p+.25)-.5),
        2*ma.frac(p+.5)-1,1-2*ma.frac(p+.5),2*(p<.5)-1,hold)) : *(1-waiting) : si.smooth(ba.tau2pole(1/(2*ma.PI*30)));
};
timeDepth = pow(hslider("time_amount",0,0,1,.00001),3)*(1+3*checkbox("times_four"));
wander = checkbox("wobble")*hslider("wobble_amount",0,0,1,.00001);
speed = hslider("wobble_type",.5,0,1,.00001);
flutter(c) = wander*(no.noise_env(313+c).noise : fi.svf.lp(2+18*speed,1/sqrt(2)));

filterOn = checkbox("filter_on");
filterDepth = hslider("filter_amount",0,0,1,.00001);
hp = hslider("highpass_hz",50,20,20000.11,.001);
lp = hslider("lowpass_hz",8000,20,20000.11,.001);
hpRes = hslider("highpass_res",0,0,.3,.00001);
lpRes = hslider("lowpass_res",0,0,.3,.00001);
q(res) = .5/(1-1.45*res);
gain(res) = 1+res*(.74-res);
makeup = ba.if(filterOn,gain(hpRes)*gain(lpRes),1);
// Keep the resonance boost at the output. Normalize the recirculating path
// by each second-order section's maximum gain to avoid self-oscillation.
peak(q) = ba.if(q<=sqrt(.5),1,q/sqrt(max(.25,1-.25/(q*q))));
loopTrim = ba.if(filterOn,1/(peak(q(hpRes))*peak(q(lpRes))),1);
band(mod,x) = ba.if(filterOn,filtered,x) with {
    cutoff(f) = min(.49*ma.SR,max(20,f*pow(2,4*mod*pow(filterDepth,3))));
    filtered = x : fi.svf.hp(cutoff(hp),q(hpRes)) : fi.svf.lp(cutoff(lp),q(lpRes));
};

capacity = 262144;
bounded(d) = min(capacity-4,max(1,d));
readHead(base,mod,c,x) = it.interpolate_linear(blend,tap(first),tap(current)) with {
    initial = base : ba.sAndH(ba.time==0);
    smooth = initial+((base-initial) : si.smooth(ba.tau2pole(.2*smoothing)));
    motion = tape.warpedDelay(capacity,bounded,timeDepth,base,mod)-base+base*flutter(c);
    tap(t) = de.fdelay3(capacity,bounded(t+motion-1),x);
    blend = ba.if(repitch,0,age/float(period));
    period = int(.025*ma.SR);
    age = ba.time%period;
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

process(l,r) = inputL,inputR : (loop ~ sends) : !,!,!,!,mem,mem : decode with {
    detector = max(abs(l),abs(r));
    opened = (detector>gateThreshold) : an.amp_follower_ar(.001,gateRelease);
    gain = inputGain*ba.if(gate,opened,1);
    attenuation = max(0,1-sqrt(2)*duckThreshold/max(.000001,detector));
    reduction = 1-duck*an.amp_follower_ar(.001,duckRelease,attenuation);
    env = min(1,an.amp_follower_ar(.01,.15,detector));
    inputL = gain*ba.selectn(3,mode,(l,(l+r)/sqrt(2),.5*(l+r)));
    inputR = gain*ba.selectn(3,mode,(r,0,.5*(l-r)));
    sends(a,b,u,v) = feedback*ba.if(ping,feedback*b,a),ba.if(ping,a,feedback*b),u,v;
    loop(a,b,u,v,x,y) = pair(left,right) with {
        left = path(0,time(0),a,x,u);
        right = path(1,ba.if(linked,time(0),time(1)),b,y,v);
        pair(l,r) = send(l,u),send(r,v),plate(0,p,q),plate(1,q,p),wetTap(l,u),wetTap(r,v) with {
            p = ba.if(location==0,x,l);
            q = ba.if(location==0,y,r);
        };
    };
    wetTap(tap,late) = makeup*ba.if(location==0,tap,tap+late);
    // Only the Feedback position recirculates reflections. Limit that
    // extra path as either the plate or the delay approaches unity gain.
    limit = min(1,.2*(1-retain)*max(0,1-abs(feedback))/max(.000001,room*abs(feedback)));
    send(tap,late) = loopTrim*ba.if(location==2,tap+limit*late,tap);
    path(c,d,prev,x,late) = band(mod,readHead(d*ma.SR,mod,c,write)) with {
        mod = modulation(c,env);
        write = clip(x+prev+hiss(c)+ba.if(location==0,late,0));
    };
    decode(a,b) = blend(l,mid+side),blend(r,mid-side) with {
        mid = ba.if(ms,a,.5*(a+b));
        side = width*ba.if(ms,b,.5*(a-b));
    };
    blend(x,y) = (1-active)*x+active*output*(dryGain*ba.if(clipDry,clip(inputGain*x),x)+wetGain*reduction*y);
};
