import("stdfaust.lib");
low = hslider("low",1,0,1.996,.000001)*checkbox("low_on");
mid = hslider("mid",1,0,1.996,.000001)*checkbox("mid_on");
high = hslider("high",1,0,1.996,.000001)*checkbox("high_on");
loHz = hslider("low_hz",250,20,20000,0.001);
hiHz = hslider("high_hz",2500,20,20000,0.001);
steep = checkbox("steep");
butter = library("butterworth.lib");
split(filter,hz,x) = ba.if(steep,crossover(4),crossover(2)) with {
    crossover(order) = x : seq(i,2,butter.cascade(filter,order,hz,1));
};
channel(x) = low*split(fi.svf.lp,loHz,x) + mid*split(fi.svf.lp,hiHz,upper) + high*split(fi.svf.hp,hiHz,upper)
with { upper = split(fi.svf.hp,loHz,x); };
process = channel,channel;
