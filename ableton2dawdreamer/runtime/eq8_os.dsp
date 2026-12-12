import("stdfaust.lib");
import("eq8_curves.lib");
oversample = library("oversample2.lib");
// An LTI cascade needs just one interpolation filter. Supply its even and odd
// samples to each section and retain the even output after the last section.
upsample = oversample.upsample;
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
