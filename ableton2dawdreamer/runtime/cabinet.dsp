import("stdfaust.lib");
guitar = library("guitar.lib");

// Each far-mic reflection loses energy over the distance travelled.
// Attenuate the delay line on every pass through the diffuser.
scatter(ms) = (+ <: bounce, *(.64)) ~ *(-.64) : mem,_ : + with {
    bounce = de.delay(1024,int(.001*ms*ma.SR)-1) : *(exp(0-.024*ms));
};
room = de.delay(512,int(.00354*ma.SR)) : scatter(5.3) : scatter(7.1)
     : scatter(9.7) : scatter(13.1) : scatter(16.7) : fi.svf.lp(4700,.68);
// Early reflection times are shared across the measured far-mic responses.
// Send the later, diffuse field through a separate low-pass path.
early(x) = .03*(tap(4.06)+tap(4.96)+tap(5.77)+tap(7.88)+tap(10.67)+tap(11.86))
         + .04*(tap(13.56)-tap(13.82)+tap(14.71)-tap(15.6)-tap(19.63)+tap(19.88)+tap(32.34))
    with { tap(ms) = x : de.delay(2048,int(.001*ms*ma.SR+.5)); };
// Static selectors compile away. Automated responses run in parallel
// so a microphone change preserves the history of the incoming signal.
micResponse(s,p,d,filter,x) = filter(x)*(speaker==s)*(position==p)*(dynamic==d);
mic(x) = direct + (position==2)*(reflections+.38*room(direct)) with {
    direct = response(x);
    reflections = direct : fi.svf.lp(5600,.68) : early;
};
process = guitar.stereo(mic);
