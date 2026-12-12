import("stdfaust.lib");
pedal = library("pedal.lib");

// Interpolation and antialiasing use the same four-phase windowed-sinc kernel.
halfWidth = 32;
sinc(d) = sin(ma.PI*d)/(ma.PI*d);
kernel(d) = sinc(d)*(.42+.5*cos(ma.PI*d/halfWidth)+.08*cos(2*ma.PI*d/halfWidth));
phase(0,x) = x@halfWidth;
phase(i,x) = sum(k,2*halfWidth,kernel(k-halfWidth+i/4.)*(x@k));
upsample(x) = par(i,4,phase(i,x));
downsample = (phase(0),phase(3)',phase(2)',phase(1)') :> *(1./4);

channel = pedal.channel(4,upsample,downsample,2*halfWidth);
process = channel,channel;
