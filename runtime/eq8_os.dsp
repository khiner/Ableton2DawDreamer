import("stdfaust.lib");
import("eq8_curves.lib");
// An LTI cascade needs just one interpolation filter. Supply its even and odd
// samples to each section and retain the even output after the last section.
// Odd polyphase coefficients from the matched Live oversampled high-pass,
// low-pass and bell impulse responses. The even phase is a pure delay.
upsample(x) = x@16,sum(k,16,coeff(k)*(x@(15-k)+x@(16+k))) with {
    coeff(k) = ba.selectn(16,k,(0.6340470426, -0.2045990176, 0.1150026108, -0.0744143600,
        0.0506416569, -0.0349589528, 0.0240113870, -0.0162013088,
        0.0106310664, -0.0067187194, 0.0040460757, -0.0022908256,
        0.0011959477, -0.0005578873, 0.0002191227, -0.0000619044));
};
section(mode,gain,f,q) = tick ~ (_,_) : !,!,_,_ with {
    A = pow(10,gain/40);
    hz = tan(f*ma.PI/(2*ma.SR));
    g = hz*ba.if(mode==2,1/sqrt(A),ba.if(mode==5,sqrt(A),1));
    k = ba.if(mode==3,1/(A*q),1/q);
    norm = 1/(1+g*(g+k));
    mix(x,v,w) = ba.selectn(7,int(mode),(x,x-k*v-w,x+k*(A-1)*v+(A*A-1)*w,
        x+k*(A*A-1)*v,x-k*v,A*A*x+k*(1-A)*A*v+(1-A*A)*w,w));
    // Carry the even output past the odd tick and restore the phase order.
    tick = seq(phase,2,(step,_ : _,_,ro.cross(2)));
    step(s,t,x) = 2*v-s,2*w-t,mix(x,v,w) with {
        v = (s+g*(x-t))*norm;
        w = t+g*v;
    };
};
band = bankBand(section);
